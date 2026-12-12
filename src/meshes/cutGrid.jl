# Embed cut cells in an OctreeGrid.
# cutCells.jl computes geometry; this file connects it to the mesh, as stages 3
# to 8 of the octree's build ('buildOctree'). In the mesh they build,
# cellVolume returns fluid volume, faceArea returns aperture, and
# embedded-wall normals and centroids come from the level set.
#
# Covered cells become GHOST, the embedded wall becomes a real face, and
# zero-aperture faces join the same boundary group. This keeps every covered
# ghost in a valid state for boundary filling.
#
# State redistribution later in this file makes the uncut time step stable.
# Regridding rebuilds the mesh with the body rather than remapping the cut
# geometry.

"""
    embedBoundary!(grid::OctreeGrid, geom; names = :wall, t = 0.0, redistribute = true)

Cut the body `geom` into an octree: a cell the surface crosses keeps its fluid
part and gains a wall face along the surface, a cell in the solid leaves the
mesh, and the grid's mesh is rebuilt from its leaves with the body, which it
then carries through every regrid. Embedding again replaces the body.

`names` maps the geometry's tags to boundary groups, a `Symbol` for all of them
or a `Dict` or vector of one per tag. The groups are made without conditions,
so a driver attaches one to each as to any group:

```julia
grid = Oblique.OctreeGrid(x0, x1; level = 6)
Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.2); names = :cylinder)
Oblique.setBC!(grid, :cylinder, Oblique.SlipWall())
```

`redistribute` builds state redistribution's neighbourhoods, which stabilise
small cut cells at the uncut cell's step; a run with an implicit step, heat
conduction or incompressible flow, passes `false`. It is a collective; a
decomposed grid needs `haloDepth = embeddedHaloDepth(problem, scheme)`. A body
that cuts no cell, and a surface name that is a side of the domain, are
refused.
"""
function embedBoundary!(grid::OctreeGrid{D}, geom::ImplicitGeometry{D};
                        names = :wall, t = 0.0, redistribute::Bool = true) where {D}
  body   = EmbeddedBody(geom, names, Float64(t), redistribute)
  n      = grid.nInteriorCells
  leaves = [(Int64(grid.cellLevel[c]), ntuple(d -> grid.cellIJK[c,d], Val(D))) for c = 1:n]
  owned  = Bool[_ownsLeaf(grid, c) for c = 1:n]
  p      = grid.partition
  new    = buildOctree(Val(D), leaves, Int(grid.maxLevel), grid.x0, grid.x1; owned = owned,
                       partition = Partition(p.comm, p.rank, p.nRanks, p.neighbour,
                                             p.haloDepth, Int64[]),
                       recipe = body, periodic = Tuple(grid.periodic))

  # A group both meshes have keeps its condition.
  for (name, group) in new.boundaryGroup
    haskey(grid.boundaryGroup, name) || continue
    bc = grid.boundaryGroup[name].boundaryCondition
    bc isa UndefBoundaryCondition || setBoundaryCondition!(group, bc)
  end
  adoptDomain!(grid, new)
  return grid
end

# The groups an embedded body's surfaces fill, whose faces have the level set's
# normal; none on a grid without a body.
bodySurfaceNames(grid::Grid) =
  grid.recipe isa EmbeddedBody ?
    collect(values(surfaceNameTable(grid.recipe.geom, grid.recipe.names))) : Symbol[]

# A copy across a periodic side takes its leaf's cut geometry as any halo cell
# takes its owner's, positions included, which would put a copy's wall a root
# box from where the copy stands. So a body is kept clear of the periodic
# halo: every copy, and the leaf it stands for, is uncut. A collective.
function _checkPeriodicBody(grid::OctreeGrid{D}, geom, t, classes) where {D}
  any(grid.periodic) || return
  bad = false
  for c = _nRootLeaves(grid) + 1 : grid.nInteriorCells
    lim   = Int64(1) << grid.cellLevel[c]
    shift = [fld(grid.cellIJK[c,d], lim) * grid.rootSize[d] for d = 1:D]
    (classes[c] === UNCOVERED &&
     classifyCell(grid, c, Translated(geom, shift), t) === UNCOVERED) || (bad = true)
  end
  globalOr(grid, bad) &&
    error("embedBoundary!: the body reaches the halo across a periodic side, where a ",
          "cell and its copy would be cut differently, or a copy given its leaf's wall. ",
          "Keep the body at least the halo's depth in cells from every periodic side.")
  return
end

# Stages 3 to 8 of 'buildOctree': 'body' embedded in 'bare', the mesh of the
# leaves, as the parts of the mesh that has it. Covered cells become ghosts in
# place, and the wall faces and their ghosts are appended.
function _embedBody(bare::OctreeGrid{D}, parts, body::EmbeddedBody) where {D}
  geom, t = body.geom, body.t

  # --- 3. Halo layers, measured before covered cells leave the stencils ---
  haloLayer = isDecomposed(bare) ?
      closureLayers(bare, ownedFlags(bare), bare.partition.haloDepth) :
      zeros(Int, bare.nCells)

  # --- 4. Classification ---
  table   = surfaceNameTable(geom, body.names)
  classes = classifyCells(bare, geom, t)
  _checkPeriodicBody(bare, geom, t, classes)

  # --- 5. Cut geometry, a halo cell's from its owner ---
  cut0 = cutGeometry(bare, geom; t = t, classes = classes)
  nDeg, nSmall, minFrac = _adoptHaloCutGeometry!(bare, cut0)
  nCut = length(cut0)
  # Fail only if the body cuts no cell on any rank.
  globalSum(bare, nCut) > 0 ||
    error("embedBoundary!: the geometry cuts no cell of this grid. Either it ",
          "misses the domain entirely, or it is smaller than a cell -- ",
          "classCounts(grid, geom) says which.")

  nCellsOld, nFacesOld = bare.nCells, bare.nFaces
  nCells,    nFaces    = nCellsOld + nCut, nFacesOld + nCut

  # --- 6. Covered cells, wall faces and their ghosts, boundary groups ---
  #
  # A covered cell leaves the fluid but stays a leaf of the tree, so it keeps
  # its identity. The ghost takes the cut cell's own level and IJK, so
  # 'cellSize' gives the mirrored ghost the same size as the cell it mirrors;
  # 'faceDistance' is overridden for a wall face rather than reading these
  # coordinates. The fluid side is always L, so the normal points out of the
  # fluid.
  # The closure that prunes the stencils reads 'cellType', so it is assigned once.
  leafType = copy(parts.cellType)
  for c = 1 : nCellsOld
    (classes[c] === COVERED && isNotGhost(bare, c)) || continue
    leafType[c] = GHOST
  end
  cellType = vcat(leafType, fill(GHOST, nCut))

  cutCell   = cut0.cutCell
  wallFace  = Int64[nFacesOld + k for k = 1 : nCut]
  wallGhost = Int64[nCellsOld + k for k = 1 : nCut]
  LCellV    = vcat(parts.LCell, cutCell)
  RCellV    = vcat(parts.RCell, wallGhost)

  cellFacesList = [Int64[] for _ = 1 : nCells]
  for f = 1 : nFacesOld
    push!(cellFacesList[LCellV[f]], f)
    push!(cellFacesList[RCellV[f]], f)
  end
  for k = 1 : nCut
    push!(cellFacesList[cutCell[k]], wallFace[k])
    push!(cellFacesList[wallGhost[k]], wallFace[k])
  end

  # The wall faces are cut faces too: their "aperture" is the wall's area,
  # which is what faceArea must return for them.
  cutIndex      = vcat(cut0.cutIndex, zeros(Int32, nCut))
  faceCutIndex  = vcat(cut0.faceCutIndex, zeros(Int32, nCut))
  cutFace       = copy(cut0.cutFace)
  faceAreaV     = copy(cut0.faceArea)
  faceCentroidV = copy(cut0.faceCentroid)
  for k = 1 : nCut
    push!(cutFace, wallFace[k])
    push!(faceAreaV, wallArea(cut0, k))
    faceCentroidV = vcat(faceCentroidV, reshape(cut0.wallCentroid[k,:], 1, D))
    faceCutIndex[wallFace[k]] = length(cutFace)
  end

  # A wall face's spacing is twice its cut cell's wall distance, as a ghost is
  # mirrored everywhere else.
  distance(f) = f > nFacesOld ? 2.0 * wallDistance(cut0, f - nFacesOld) : faceDistance(bare, f)

  # Groups contain wall faces and zero-aperture faces beside covered cells. A
  # wall face has its fluid on L, so its normal points out of the flow (-1).
  members = Dict(name => Tuple{Int64,Int64,Int64,Int64}[] for name in values(table))
  for k = 1 : nCut
    name = table[cut0.wallTag[k]]
    push!(members[name], (cutCell[k], wallGhost[k], wallFace[k], -1))
  end
  for f = 1 : nFacesOld
    l, r = LCellV[f], RCellV[f]
    lg, rg = cellType[l] === GHOST, cellType[r] === GHOST
    lg == rg && continue                       # both live, or both buried
    live, buried = lg ? (r, l) : (l, r)
    classes[buried] === COVERED || continue    # a domain boundary, not the body
    cellType[live] === GHOST && continue
    # The surface the buried cell is nearest to names the group, as the
    # staircase's markers do.
    name = table[surfaceTag(geom, cellCentroid(bare, buried), t)]
    push!(members[name], (live, buried, f, lg ? 1 : -1))
  end

  groups = copy(parts.groups)
  for (name, ms) in members
    any(g -> first(g) === name, parts.groups) &&
      error("embedBoundary!: the grid already has a boundary group named ",
            name, ". Surface names must not collide with the domain sides.")
    group = BoundaryFaces(length(ms))
    for (ib, (b, g, f, nd)) in enumerate(ms)
      group.bcell[ib] = b
      group.gcell[ib] = g
      group.bface[ib] = f
      group.normalDirection[ib] = nd
      group.dx[ib] = distance(f)
    end
    push!(groups, name => group)
  end

  # --- 7. Stencils without covered cells, so gradients never sample the solid ---
  stencil = ntuple(3) do s
    lists = [Int64[] for _ = 1 : nCells]
    for c = 1 : nCellsOld
      for nb in entries(parts.stencil[s], c)
        cellType[nb] === GHOST || push!(lists[c], nb)
      end
    end
    CSRList(lists)
  end

  # --- 8. Redistribution neighbourhoods ---
  #
  # Fixed geometry of the embedded mesh. 'redistribute = false' turns them
  # off, which is what makes them testable: without them, a sliver makes the
  # uncut CFL unstable.
  srd = body.redistribute ?
    buildRedistribution(_EmbeddedCells(bare, cut0, cellType,
                                       stencil[stencilIndex(WideNeighbours())]), haloLayer) :
    emptyRedistribution()

  cut = CutGeometry{D,Float64}(
      cutIndex, cut0.cutCell, cut0.cutVolume,
      cut0.wallAreaVec, cut0.wallCentroid, cut0.wallDist, cut0.fluidCentroid,
      cut0.wallTag,
      faceCutIndex, cutFace, faceAreaV, faceCentroidV,
      cut0.nCovered, nDeg, nSmall, minFrac, srd)

  return merge(parts, (
      nCells         = nCells,
      nFaces         = nFaces,
      nComputedFaces = nFaces,
      cellType       = cellType,
      nBoundaryCells = parts.nBoundaryCells + nCut,
      nBoundaryFaces = parts.nBoundaryFaces + nCut,
      nWallFaces     = nCut,
      LCell          = LCellV,
      RCell          = RCellV,
      faceAxis       = vcat(parts.faceAxis, fill(Int64(WALL_FACE), nCut)),
      faceOwner      = vcat(parts.faceOwner, cutCell),
      cellLevel      = vcat(parts.cellLevel, parts.cellLevel[cutCell]),
      cellIJK        = vcat(parts.cellIJK, parts.cellIJK[cutCell, :]),
      domainCell     = vcat(parts.domainCell, fill(Int64(-1), nCut)),
      cellFaces      = CSRList(cellFacesList),
      stencil        = stencil,
      cut            = cut,
      groups         = groups))
end

# Exchange cut geometry that a rank cannot compute locally. Classification and
# apertures need only the local cell or face, so they are bit-identical wherever
# that cell is present. The exception is what the divergence theorem derives: the
# cut volume, wall area vector and wall distance are sums over the cell's
# whole face list, and a halo cell's is truncated at the seam. The fix is the
# one the solver already makes for 'U': compute what you own, take the rest
# from the owner. One exchange, at setup, of '2D+3' numbers; exact rather
# than close, since the owner's face list is the serial one in serial order.
#
function _adoptHaloCutGeometry!(grid::OctreeGrid{D},
                                cut::CutGeometry{D,Float64}) where {D}
  if isDecomposed(grid)
    ncol = 3*D + 3
    A    = zeros(Float64, grid.nCells, ncol)
    for k = 1 : length(cut)
      c = cut.cutCell[k]
      A[c, 1] = cut.cutVolume[k]
      for d = 1:D
        A[c, 1 + d]         = cut.wallAreaVec[k, d]
        A[c, 1 + D + d]     = cut.wallCentroid[k, d]
        A[c, 2*D + 2 + d]   = cut.fluidCentroid[k, d]
      end
      A[c, 2*D + 2] = cut.wallDist[k]
      # The degenerate flag travels with the values it describes: after the
      # exchange this rank's copy is the owner's, clamping included.
      full = cellVolumeUncut(grid, c)
      aw   = sqrt(sum(cut.wallAreaVec[k,d]^2 for d = 1:D))
      A[c, ncol] = (aw <= 0 || cut.cutVolume[k] <= MIN_CUT_FRACTION * full ||
                    cut.cutVolume[k] >= full) ? 1.0 : 0.0
    end

    ws = Workspace(2 * ncol * (haloSendCount(grid.partition) +
                               haloRecvCount(grid.partition)) + 8)
    exchangeHalo!(grid, A, ws, SerialExec())

    for k = 1 : length(cut)
      c = cut.cutCell[k]
      isOwned(grid, c) && continue
      cut.cutVolume[k] = A[c, 1]
      for d = 1:D
        cut.wallAreaVec[k, d]   = A[c, 1 + d]
        cut.wallCentroid[k, d]  = A[c, 1 + D + d]
        cut.fluidCentroid[k, d] = A[c, 2*D + 2 + d]
      end
      cut.wallDist[k] = A[c, 2*D + 2]
    end
  end

  nDeg, nSmall, minFrac = 0, 0, 1.0
  for k = 1 : length(cut)
    c    = cut.cutCell[k]
    full = cellVolumeUncut(grid, c)
    frac = cut.cutVolume[k] / full
    minFrac = min(minFrac, frac)
    frac < SMALL_CELL_FRACTION && (nSmall += 1)
    aw = sqrt(sum(cut.wallAreaVec[k,d]^2 for d = 1:D))
    (aw <= 0 || cut.cutVolume[k] <= MIN_CUT_FRACTION * full ||
     cut.cutVolume[k] >= full) && (nDeg += 1)
  end
  return nDeg, nSmall, minFrac
end

# A covered cell is GHOST, but its value still travels by halo
# exchange, being a leaf of the tree and in the partition's index lists --
# see 'collectGhostRows!' for what goes wrong if every rank states its own
# equation for one instead of just the owner.
# A cut cell's value lives at its fluid centroid; every other cell's at the
# box centroid. See valueLocation in grid.jl for why this is not folded into
# 'cellCentroid'.
@inline function valueLocation(grid::OctreeGridView{D}, c::Integer) where {D}
  k  = grid.cut.cutIndex[c]
  fc = grid.cut.fluidCentroid
  return k > 0 ? SmallVec(d -> fc[k, d], Val(D)) : cellCentroid(grid, c)
end

@inline ghostArrivesByExchange(grid::OctreeGrid, cell::Int) =
  isCoveredCell(grid.cut, cell) && !isOwnedCovered(grid.cut, cell)

# The geometric identity, measured in the form the residual uses it.
# 'checkCutInvariants' asserts 'sum_f A_f n_f == 0.0' exactly from the stored
# wall area vector; the residual instead sums 'wallArea * wallNormal', an ulp
# off. This returns the worst of that residual over the mesh.
function wallClosureError(grid::OctreeGrid{D}) where {D}
  worst = 0.0
  for k = 1 : length(grid.cut)
    c  = grid.cut.cutCell[k]
    # Owned cells only: a halo cell's face list stops at the seam, so the sum
    # below would be a statement about the decomposition. Its owner reports it.
    isOwned(grid, c) || continue
    s  = SmallVec(d -> 0.0, Val(D))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      s = s - (sgn * faceArea(grid, f)) * faceNormal(grid, f)
    end
    scale = 0.0
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      scale += faceArea(grid, f)
    end
    scale > 0 && (worst = max(worst, maximum(abs.(s)) / scale))
  end
  return worst
end


# State redistribution's neighbourhoods.
# What makes the uncut time step legitimate. Embedding a body leaves one thing
# broken on purpose: the time step is the uncut cell's, so a cut cell of
# volume fraction 1e-4 gets the same 'dt' as its whole neighbours and is
# unstable. State redistribution is the operator that earns that step back; its
# neighbourhoods are built here, with the mesh, and it is applied in
# 'redistribution.jl'.
#
# What state redistribution is (Berger & Giuliani 2021; the weighted form,
# Giuliani et al. 2022, AMReX-EB's default). After the update, before anything
# reads the result: (1) every cell has a merging neighbourhood, itself if
# healthy, grown outward for a small cell until it holds at least one whole
# cell's worth of volume; (2) each neighbourhood is averaged,
# 'Qhat_i = (sum_{j in N_i} w_j Q_j) / W_i' with 'w_j = V_j/kappa_j' (kappa_j
# = how many neighbourhoods contain j); (3) each cell takes the mean of the
# neighbourhoods containing it, 'Q_j^new = (1/kappa_j) sum_{i: j in N_i} Qhat_i'.
# The 'V_j/kappa_j' weighting in step 2 IS the conservation argument: it makes
# 'sum_j V_j Q_j^new == sum_j V_j Q_j' by regrouping the double sum first by
# neighbourhood, then by cell.
#
# Both steps are written as corrections:
# 'Qhat_i = Q_o + sum_j w_j (Q_j - Q_o) / W_i' is algebraically
# the weighted mean but numerically exact for a uniform state, since every
# term vanishes when the cells agree -- which matters because this operator
# runs after every stage and a plain mean would slowly dismantle freestream
# preservation.
#
# 'advance!' applies it after every stage, before
# 'constrainU!', or the bounds check would fail on a sliver state this was
# about to fix.
#

# Required halo depth.
#
# The operator is a gather and writes only owned cells, so no value
# crosses a seam, but the structure does: to write an owned cell 'j' a rank
# needs every neighbourhood containing 'j', every member of those
# neighbourhoods, and 'kappa' for every one of those members -- which chased
# through naively needs a halo of depth '4k' ('k' = how many layers a
# neighbourhood grows). The chain is broken at 'kappa': it is an integer per
# cell, computed exactly for owned cells (every neighbourhood containing one
# is rooted within 'k' steps, inside the halo), then given to halo cells by
# one ordinary 'exchangeHalo!' -- integers survive the round trip exactly, and
# this is the only communication state redistribution does. With 'kappa'
# right everywhere the requirement collapses to 'haloDepth >= 2k'; 'k' is 1
# for every body measured.
#
# 'k' is measured, 'globalMax''d (making the check identical, and so
# collective, on every rank), and tested: a body that needs more is refused
# with the depth to rebuild the grid with. 'layer' is how far each cell is
# from this rank's owned set, in the halo's own closure steps, computed
# before the embedding surgery (which prunes covered cells from the stencils
# and would move the layers it describes).
# Build fixed neighbourhood geometry once per embedded mesh,
# in the same setup pass as the cut geometry itself.
#
# The embedded mesh as its neighbourhoods read it while it is being built: the
# leaves' mesh, the body's cut geometry on it, which cells are ghosts now, and
# the wide stencil without the covered cells.
struct _EmbeddedCells{G,C,L}
  bare     :: G
  cut      :: C
  cellType :: Vector{CellType}
  wide     :: L
end

@inline _fluidVolume(e::_EmbeddedCells, c) = cutCellVolume(e.cut, e.bare, c)

function buildRedistribution(e::_EmbeddedCells, layer::Vector{Int})
  grid = e.bare
  cut  = e.cut

  # No early return for a rank whose piece of the mesh has no cut cell in it:
  # the depth check and the kappa exchange below are collectives, and a rank
  # that skips one leaves the others waiting in it. It reaches both with
  # nothing to contribute, which is what they are written to accept.
  haloL = grid.partition.haloDepth
  dec   = isDecomposed(grid)

  # Which cells need merging: a cut cell that has lost more than half its
  # volume. A healthy cut cell is left completely alone, and so is every whole
  # cell -- the operator's cost is proportional to the surface, like everything
  # else in this stage.
  small = Int64[]
  for k = 1 : length(cut)
    c = cut.cutCell[k]
    e.cellType[c] === GHOST && continue
    _fluidVolume(e, c) < SRD_MERGE_FRACTION * cellVolumeUncut(grid, c) &&
      push!(small, c)
  end

  # Every rank reaches the collective below, including one whose piece of the
  # mesh has no small cell in it at all.
  kept   = Int64[]
  lists  = Vector{Vector{Int64}}()
  under  = 0
  kMax   = 0
  for c in small
    members, full, nLayers, truncated = _growNeighbourhood(e, c, layer, haloL, dec)
    # A growth that ran into the outermost halo layer is this rank's artefact,
    # not a real neighbourhood -- dropped rather than kept short, since such a
    # root is further than 'k' steps from anything this rank owns and so
    # contains none of the cells the gather writes (depth is checked below).
    truncated && continue
    push!(kept, c)
    push!(lists, members)
    full || (under += 1)
    kMax = max(kMax, nLayers)
  end

  # The one requirement, collective in both directions: every rank measures,
  # every rank sees the same 'k', so every rank raises or none does.
  kGrow = dec ? globalMax(grid, kMax) : kMax
  if dec && haloL < 2 * kGrow
    error("state redistribution: this body needs a halo of depth ", 2 * kGrow,
          " and the grid was built with ", haloL, ". A merging neighbourhood ",
          "here grows ", kGrow, kGrow == 1 ? " layer" : " layers",
          ", and a rank has to see twice that to ",
          "reproduce the serial answer exactly. Rebuild the grid with ",
          "haloDepth = ", 2 * kGrow, " (partitionedOctreeGrid takes it), or ",
          "refine the mesh at the body so the neighbourhoods stop growing.")
  end

  owners = copy(kept)

  # Every cell that appears in a grown neighbourhood is touched. One that is
  # not itself small also needs its own trivial neighbourhood, or kappa would
  # count it short and the conservation identity would not close.
  inKept  = Set{Int64}(kept)
  touched = Int64[]
  seen    = Set{Int64}()
  for L in lists, j in L
    j in seen && continue
    push!(seen, j); push!(touched, j)
  end
  sort!(touched)
  for j in touched
    j in inKept && continue
    push!(owners, j)
    push!(lists, Int64[j])
  end

  # kappa, per cell rather than per touched cell, so it is a field the halo
  # exchange can carry. Counted locally -- exact on every owned cell -- and
  # then taken from the owner on every halo cell.
  nN    = length(owners)
  index = Dict(j => t for (t, j) in enumerate(touched))
  memberLists = [Int64[] for _ = 1 : length(touched)]
  for i = 1 : nN, j in lists[i]
    push!(memberLists[index[j]], Int64(i))
  end

  kappa = zeros(Int64, grid.nCells)
  for (t, j) in enumerate(touched)
    kappa[j] = length(memberLists[t])
  end
  _exchangeKappa!(grid, kappa)

  # Is anyone redistributing? Not the same question as "am I" -- the operator
  # exchanges the halo every stage, and a rank that skipped that because its
  # own piece has no small cell would leave the others waiting in it.
  active = dec ? globalOr(grid, nN > 0) : nN > 0
  if nN == 0
    return active ?
      StateRedistribution(Int64[], CSRList(Vector{Int64}[]), Float64[], Float64[],
                          Int64[], CSRList(Vector{Int64}[]), 0, 0, 1.0, 0,
                          kGrow, true) :
      emptyRedistribution()
  end

  # The gather sums over the neighbourhoods containing a cell, and float
  # addition is not associative, so the summation order is part of the
  # answer. Ordered by the root's leaf identity, not the local neighbourhood
  # index, which a decomposition renumbers -- the same reason
  # '_growNeighbourhood' breaks its ties on 'domainCellId'.
  for ms in memberLists
    sort!(ms, by = i -> domainCellId(grid, owners[i]))
  end

  nbhd  = CSRList(lists)
  nbhdWeight = Vector{Float64}(undef, length(nbhd.value))
  nbhdWsum   = zeros(Float64, nN)
  for i = 1 : nN
    for p = nbhd.offset[i] : nbhd.offset[i+1] - 1
      j = nbhd.value[p]
      w = _fluidVolume(e, j) / kappa[j]
      nbhdWeight[p] = w
      nbhdWsum[i]  += w
    end
    nbhdWsum[i] > 0 ||
      error("state redistribution: neighbourhood of cell ", owners[i],
            " has no volume at all")
  end

  maxSize   = maximum(length(L) for L in lists)
  minMerged = minimum(_fluidVolume(e, c) / cellVolumeUncut(grid, c) for c in kept)

  return StateRedistribution(owners, nbhd, nbhdWeight, nbhdWsum,
                             touched, CSRList(memberLists),
                             length(kept), maxSize, minMerged, under, kGrow, active)
end

# The one message state redistribution sends, and it sends it once. 'kappa'
# is a small non-negative integer per cell, so it survives the float arena
# exactly -- a value that did not would raise rather than be silently
# rounded. The arena is built here rather than taken from the caller, since
# this is setup: the solution's workspace does not exist yet when a driver
# embeds a body.
function _exchangeKappa!(grid::OctreeGrid, kappa::Vector{Int64})
  isDecomposed(grid) || return
  part = grid.partition
  ws   = Workspace(2 * (haloSendCount(part) + haloRecvCount(part)) + 8)

  buf = zeros(Float64, grid.nCells)
  for c = 1 : grid.nCells
    buf[c] = Float64(kappa[c])
  end
  exchangeHalo!(grid, buf, ws, SerialExec())
  for n in part.neighbour, c in n.recvCells
    k = round(Int64, buf[c])
    Float64(k) == buf[c] ||
      error("state redistribution: kappa did not survive the exchange exactly ",
            "(got ", buf[c], " for cell ", c, ")")
    kappa[c] = k
  end
  return
end

# Grow one cell's neighbourhood until it holds a whole cell's worth of volume.
# The order cells are added in must prefer merging into the fluid (away from
# the wall, sorted by distance along the inward wall normal) and must be
# deterministic and independent of mesh numbering, so ties break on leaf
# identity rather than local cell index, which a decomposition renumbers.
function _growNeighbourhood(e::_EmbeddedCells, c::Int, layer::Vector{Int},
                           haloL::Integer, dec::Bool)
  grid    = e.bare
  target  = cellVolumeUncut(grid, c)
  members = Int64[c]
  vol     = _fluidVolume(e, c)

  inward = -wallNormal(e.cut, e.cut.cutIndex[c])
  xc     = cellCentroid(grid, c)

  seen      = Set{Int64}((c,))
  frontier  = Int64[c]
  nLayers   = 0
  truncated = false
  while vol < target && !isempty(frontier)
    # A cell in the outermost halo layer has a stencil that stops at the
    # seam, so expanding it reads a mesh that is not all here. Recorded, not
    # worked around: the caller drops the neighbourhood. Serially every layer
    # is 0 and this never fires.
    dec && any(f -> layer[f] < 0 || layer[f] >= haloL, frontier) &&
      (truncated = true; break)
    nLayers += 1

    cand = Int64[]
    for f in frontier, nb in entries(e.wide, f)
      (nb in seen || e.cellType[nb] === GHOST) && continue
      push!(seen, nb)
      _fluidVolume(e, nb) > 0 && push!(cand, nb)
    end
    isempty(cand) && break

    sort!(cand, by = nb -> (-dot(cellCentroid(grid, nb) - xc, inward),
                            domainCellId(grid, nb)))
    for nb in cand
      push!(members, nb)
      vol += _fluidVolume(e, nb)
      vol >= target && break
    end
    frontier = cand
  end
  # 'false' means the neighbourhood ran out of fluid before reaching a whole
  # cell's worth -- the body has pinched the domain there. Reported, not
  # raised: the operator still does the best average available.
  return members, vol >= target, nLayers, truncated
end
