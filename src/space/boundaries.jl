# Boundary conditions.
# A condition may set ghost values, assemble ghost equations, or provide rows
# to a matrix-free operator. All three are derived from ONE statement of the
# relation the ghost satisfies, which is 'ghostRelation':
# U_ghost = sum_j a[j]*U[src[j]] + b, one relation per variable.
# 'ghostCoefficients' is its two-point spelling, U_ghost = a*U_interior + b,
# the same for every variable, and is what every condition here writes.


function ghostCoefficients(bd::BoundaryCondition, physics, dx)
  error("Boundary condition not implemented: $(typeof(bd)). Provide either a ",
        "ghostCoefficients method (if U_ghost = a*U_interior + b describes it), ",
        "a ghostRelation method (if it relates the ghost to several cells), ",
        "or an evaluateBoundary! / assembleBoundaryEquation! method.")
end

# Whether cell c is a condition's ghost. A periodic ghost holds its image's
# state, so a face onto one is an interior face.
@inline conditionGhost(grid, c) = isGhost(grid, c) && periodicImage(grid, c) == 0

# The cell whose state c holds: a periodic ghost's image, and c itself otherwise.
@inline function stateCell(grid, c)
  p = periodicImage(grid, c)
  return p == 0 ? c : p
end

# A condition's vector given as a function of position, 'x -> value', taken at
# each face's centroid. The function must be isbits for a device run, as a
# closure over numbers is.
struct BoundaryProfile{F}
  f :: F
end

# A condition's vector at face f, in the mesh's float type: a constant one as it
# is, a profile at the face's centroid.
@inline atFace(v::SmallVec, grid, f) = v
@inline atFace(v::BoundaryProfile, grid, f::Int) = atPoint(v, faceCentroid(grid, f))

@inline atPoint(v::BoundaryProfile, x) = profileValue(v.f(x))

# A condition's vector at each face held in an array, a row a face of the
# mesh's, in Float64, which a driver or a callback writes between steps, as
# 'Recycling' writes a recycled inflow's.
struct FaceValues{D,A<:AbstractMatrix{Float64}}
  values :: A
end

FaceValues{D}(values::AbstractMatrix{Float64}) where {D} = FaceValues{D,typeof(values)}(values)

launchConverted!(FaceValues)

@inline atFace(v::FaceValues{D}, grid, f::Int) where {D} = SmallVec(k -> v.values[f, k], Val(D))

# What a condition states at face f: itself, or for a condition whose values
# are each face's own, the condition it is there. A ghost state is formed from
# it.
@inline atFaceCondition(bd, grid, f) = bd

# Whether a condition's values change between steps, which an operator that
# assembled its ghost rows' constants once then takes again each step.
variesInTime(bd) = false

# The condition the host evaluates where it reads a relation's form, its
# sources and weights: the condition itself, or for one whose values are each
# face's own, held in the run's storage, the same relation with values the host
# holds. Such a condition varies in time, so its constants are taken again each
# step where its values are, and the rows' constants assembled from this one
# are not read.
relationForm(bd) = bd

# The constant of variable k's relation at each ghost of a group, written into
# its row's entry of 'rhs', one face a ghost, as the operator assembled it.
function relationConstants!(rhs, bd, group, hostGrid, k, physics, exec)
  ga    = boundaryArrays(hostGrid, group, exec)
  reps  = ga.ghostRep
  gcell = ga.gcell
  bcell = ga.bcell
  bface = ga.bface
  dxs   = ga.dx
  grid  = gridView(hostGrid, exec)
  forEachCell(exec, 1:length(reps)) do i
    ib = reps[i]
    rhs[gcell[ib]] = ghostRelation(bd, physics, grid, bface[ib], bcell[ib], gcell[ib], dxs[ib], k).b
  end
  return rhs
end

@inline profileValue(value::SmallVec{N}) where {N} = convert(SmallVec{N,Float64}, value)
@inline profileValue(value::Tuple) = SmallVec(map(Float64, value))

# One face's boundary relation, U_ghost = sum_j a[j]*U[src[j]] + b. The arity is
# a type parameter, so a relation is isbits and the ghost-filling loop that
# builds one per face stays a kernel. A condition returns the same arity for
# every face of its group; a stencil that is shorter on some face pads with a
# zero weight on a cell it already names, which costs an explicit zero in the
# matrix and nothing anywhere else.
struct GhostRelation{N}
  src :: SmallVec{N,Int64}
  a   :: SmallVec{N,Float64}
  b   :: Float64
end

@inline Base.length(::GhostRelation{N}) where {N} = N

@inline GhostRelation(src::Integer, a::Real, b::Real) =
  GhostRelation{1}(SmallVec{1,Int64}((Int64(src),)),
                   SmallVec{1,Float64}((Float64(a),)), Float64(b))

# A condition relating its ghost to the interior cell alone states
# 'ghostCoefficients' and never builds one of these. Overriding this instead is
# for a condition that names OTHER cells: the periodic pairing names the cell
# across the domain, and a multi-point wall would name a stencil.
@inline function ghostRelation(bd::BoundaryCondition, physics, grid, icell, ighost, dx)
  (a, b) = ghostCoefficients(bd, physics, dx)
  return GhostRelation(icell, a, b)
end

# Variable k's relation at boundary face f, which is what the three forms ask
# for. A condition whose relation is the same for every variable states the form
# above; one that differs per variable, as an inflow that fixes the velocity and
# leaves the pressure free, states this one, and may read the face.
@inline ghostRelation(bd::BoundaryCondition, physics, grid, f, icell, ighost, dx, k) =
  ghostRelation(bd, physics, grid, icell, ighost, dx)

evaluateBoundary!(bd::BoundaryCondition, group, U, V, time, physics, hostGrid, exec) =
  fillByRelation!(bd, group, U, V, time, physics, hostGrid, exec)

# A group no condition was attached to raises when its ghosts are first filled,
# naming it. Every rank fills every group, its faces or none, so every rank
# raises together.
evaluateBoundary!(::UndefBoundaryCondition, group, U, V, time, physics, hostGrid, exec) =
  error("The boundary :", group.name, " has no condition; attach one with setBC!(grid, :",
        group.name, ", condition).")

function fillByRelation!(bd, group, U, V, time, physics, hostGrid, exec)
  # Fill ghosts from U_ghost[k] = sum_j a[j]*U[src[j], k] + b.
  checkBoundarySizes(bd, physics)

  # The body reads the group's ARRAYS and never the group, which names its
  # domain and condition. Each array gets its own local because a body captures
  # what it NAMES. The same rule is why the interface takes the face's own 'dx'.
  # The view is here because a relation may name a cell the group does not list.
  ga     = boundaryArrays(hostGrid, group, exec)
  reps   = ga.ghostRep
  gcell  = ga.gcell
  bcell  = ga.bcell
  bface  = ga.bface
  dxs    = ga.dx
  grid   = gridView(hostGrid, exec)
  forEachCell(exec, 1:length(reps)) do i
    ib     = reps[i]
    ighost = gcell[ib]

    # Accumulate from the constant term: a two-point relation evaluates to
    # 'b + a*U', which is 'a*U + b' to the bit, addition being commutative.
    # A relation is Float64, like the geometry it comes from, and is applied in
    # the state's float type.
    for k in axes(U, 2)
      rel = ghostRelation(bd, physics, grid, bface[ib], bcell[ib], ighost, dxs[ib], k)
      acc = convert(eltype(U), rel.b)
      for j = 1 : length(rel)
        acc += convert(eltype(U), rel.a[j]) * U[rel.src[j], k]
      end
      U[ighost,k] = acc
    end
    updatePrimitive!(physics, U, V, ighost)
  end
  return
end

function assembleBoundaryEquation!(bd::BoundaryCondition, group, physics, grid, rows, cols,
                                   vals, rhs, k)
  # Assemble variable k's U_ghost - sum_j a[j]*U[src[j]] = b. A blocked ghost
  # may appear on several faces; sparse() sums duplicate entries, so average
  # their right-hand sides.

  gv = gridView(grid)
  for ib = 1:group.nf
    ighost = group.gcell[ib]
    rel    = ghostRelation(bd, physics, gv, group.bface[ib], group.bcell[ib], ighost,
                           group.dx[ib], k)

    push!(rows, ighost); push!(cols, ighost); push!(vals, 1.0)
    for j = 1 : length(rel)
      push!(rows, ighost); push!(cols, rel.src[j]); push!(vals, -rel.a[j])
    end
    rhs[ighost] += rel.b
  end
  return
end

# Flatten matrix-free boundary rows once at setup. Keep duplicate ghost cells
# as separate entries to match sparse assembly. A row names as many cells as its
# relation does, so the weights are stored flat with 'first' saying where each
# row's run begins -- the shape 'CSRList' gives a cell-dependent face list.
struct GhostRowList
  cell  :: Vector{Int64}     # the ghost cell, one per ROW
  first :: Vector{Int64}     # where the row's sources begin; one longer than 'cell'
  b     :: Vector{Float64}   # the row's constant term, one per row
  src   :: Vector{Int64}     # the cells the rows relate to, flat
  a     :: Vector{Float64}   # their weights, flat
end

GhostRowList() = GhostRowList(Int64[], Int64[1], Float64[], Int64[], Float64[])

Base.length(l::GhostRowList) = length(l.cell)

function pushGhostRow!(list::GhostRowList, ighost, b, src, a)
  push!(list.cell, ighost)
  push!(list.b, b)
  append!(list.src, src)
  append!(list.a, a)
  push!(list.first, length(list.src) + 1)
  return
end

function collectGhostRows!(bd::BoundaryCondition, group, physics, grid, list::GhostRowList, k)
  # State variable k's ghost equation only on the rank owning its interior
  # cell. This keeps the decomposed unknown sets disjoint and skips values
  # supplied by halo exchange.
  gv = gridView(grid)
  for ib = 1:group.nf
    icell  = group.bcell[ib]
    isOwned(grid, icell) || continue
    ighost = group.gcell[ib]
    ghostArrivesByExchange(grid, ighost) && continue

    rel = ghostRelation(bd, physics, gv, group.bface[ib], icell, ighost, group.dx[ib], k)
    pushGhostRow!(list, ighost, rel.b, rel.src, rel.a)
  end
  return
end

# Collect variable k's boundary rows in boundary-group order, each condition's
# by the form the host evaluates.
function ghostRows(physics, grid, k)
  list = GhostRowList()
  for group in values(grid.boundaryGroup)
    collectGhostRows!(relationForm(group.boundaryCondition), group, physics, grid, list, k)
  end
  return list
end

# The faces where variable k's condition states its value: a relation that
# mirrors the interior cell about it, 'U_g = 2 value - U_c', so the mean of the
# cell and its ghost is the value. Marked for owned interior cells, on the
# host, by face.
function statedFaceMask(physics, grid, k)
  stated = fill(false, grid.nFaces)
  gv     = gridView(grid)
  for group in values(grid.boundaryGroup)
    bd = relationForm(group.boundaryCondition)
    for ib = 1:group.nf
      icell = group.bcell[ib]
      isOwned(grid, icell) || continue
      rel = ghostRelation(bd, physics, gv, group.bface[ib], icell, group.gcell[ib], group.dx[ib], k)
      stated[group.bface[ib]] = length(rel) == 1 && rel.src[1] == icell && rel.a[1] == -1.0
    end
  end
  return stated
end

# A linear operator's ghost rows for variable k, grouped by ghost cell. A
# blocked or cut mesh gives one ghost several rows, one per fluid neighbour, so
# the apply sums them as a GATHER over distinct ghosts, which makes its writes
# disjoint. The rows of one ghost are a contiguous run, in the order the host
# loop collected them. 'list' is the host's, which the assembled forms and a
# sweep read; the rest is in the backend's storage, for the apply.
struct GhostRowBlock{VI,VF}
  list    :: GhostRowList
  ughost  :: VI               # each ghost cell that has a row, once
  ugFirst :: VI               # where its run starts; one longer than 'ughost'
  gfirst  :: VI               # where a row's own sources start; one longer than the rows
  ga      :: VF
  gsrc    :: VI
end

function GhostRowBlock(physics, grid, k, exec, ::Type{T}) where {T}
  ghost = ghostRows(physics, grid, k)

  # Group the rows by their ghost cell before anything sums over them. The sort
  # is stable, so each cell's rows keep their relative order and every sum over
  # them -- a diagonal, a constant term, the apply, a sweep -- is the one an
  # ungrouped list made.
  perm   = sortperm(ghost.cell; alg = MergeSort)
  sorted = GhostRowList()
  for i in perm
    r = ghost.first[i] : ghost.first[i+1] - 1
    pushGhostRow!(sorted, ghost.cell[i], ghost.b[i], view(ghost.src, r), view(ghost.a, r))
  end

  ughost  = Int64[]
  ugFirst = Int64[]
  for i in eachindex(sorted.cell)
    isempty(ughost) || sorted.cell[i] != ughost[end] || continue
    push!(ughost,  sorted.cell[i])
    push!(ugFirst, i)
  end
  push!(ugFirst, length(sorted.cell) + 1)

  st(A) = deviceStore(exec, A)
  return GhostRowBlock(sorted, st(ughost), st(ugFirst), st(sorted.first), st(T.(sorted.a)),
                       st(sorted.src))
end

# Each ghost's diagonal and constant term, summed over its rows exactly as a
# sparse assembly sums duplicate entries.
function addGhostRows!(diag, rhs, block::GhostRowBlock)
  g = block.list
  for i in eachindex(g.cell)
    diag[g.cell[i]] += 1.0
    rhs[g.cell[i]]  += g.b[i]
  end
  return
end

# The ghost rows of 'y = M x', each row subtracting its own run of weighted
# sources from its ghost, which for a two-point relation is a single term.
function applyGhostRows!(y, x, block::GhostRowBlock, exec)
  ug, first = block.ughost, block.ugFirst
  gf        = block.gfirst
  ga, gsrc  = block.ga, block.gsrc
  forEachCell(exec, eachindex(ug)) do k
    c   = ug[k]
    acc = zero(eltype(y))
    for i = first[k] : first[k+1] - 1
      r = x[c]
      for j = gf[i] : gf[i+1] - 1
        r -= ga[j] * x[gsrc[j]]
      end
      acc += r
    end
    y[c] = acc
  end
  return
end

# The ghost rows' entries for a sparse assembly, which sums duplicates.
function assembleGhostRows!(rows, cols, vals, block::GhostRowBlock)
  g = block.list
  for i in eachindex(g.cell)
    c = g.cell[i]
    push!(rows, c); push!(cols, c); push!(vals, 1.0)
    for j = g.first[i] : g.first[i+1] - 1
      push!(rows, c); push!(cols, g.src[j]); push!(vals, -g.a[j])
    end
  end
  return
end

# A condition stated as the ghost's state in the boundary's local frame, whose
# first axis is the inward normal: 'ghostState(bd, physics, frame, uLocal, vLocal, t)'.
# 'fillGhosts!' rotates the interior state in, asks for the ghost state and
# rotates it back. A nonlinear condition is stated this way; a linear one
# states its 'ghostRelation' instead.
abstract type GhostStateCondition <: BoundaryCondition end

evaluateBoundary!(bd::GhostStateCondition, group::BoundaryGroup, U, V, time, physics,
                  hostGrid, exec) =
  fillGhosts!(bd, group, U, V, time, physics, hostGrid, exec)

# Whether a condition's parameters fit the physics, checked once per call.
checkBoundarySizes(bd::BoundaryCondition, physics) = nothing

function fillGhosts!(bd, group, U, V, time, physics, hostGrid, exec)
  checkBoundarySizes(bd, physics)

  # Bound above the loop: a body may not capture 'group'. On a device the
  # arrays are the backend's own copies, with the same field names.
  ga        = boundaryArrays(hostGrid, group, exec)
  reps      = ga.ghostRep
  gcell     = ga.gcell
  bcell     = ga.bcell
  bface     = ga.bface
  normalDir = ga.normalDirection
  grid      = gridView(hostGrid, exec)
  forEachCell(exec, 1:length(reps)) do i
    ib = reps[i]
    fillGhost!(bd, physics, grid, U, V, gcell[ib], bcell[ib], bface[ib], normalDir[ib], time)
  end
  return
end

@inline function fillGhost!(bd, physics, grid::Mesh{D}, U, V, ighost, icell, iface, dir,
                            time) where {D}
  n      = faceNormal(grid, iface)
  frame  = BasisFrame(normalBasis(SmallVec(k -> n[k] * dir, Val(D)), Val(D)))
  uLocal = toFaceFrame(frame, physics, loadState(U, icell, physics))
  uGhost = fromFaceFrame(frame, physics, ghostState(atFaceCondition(bd, grid, iface), physics, frame,
                                                    uLocal, primitives(physics, uLocal), time))
  storeState!(U, ighost, uGhost)
  storePrimitives!(V, ighost, primitives(physics, uGhost))
  return
end

# By default, boundary faces use the ordinary flux with the ghost state.
# A condition that imposes its flux, such as SlipWall, overrides this method with
# 'imposeBoundaryFlux!' and states 'boundaryFlux(bd, physics, uLocal, vLocal)': the
# flux in the face frame, from the interior side's state there.
evaluateBoundaryFlux!(bd::BoundaryCondition, args...) = nothing

function imposeBoundaryFlux!(bd, group, F_f, U_fL, U_fR, physics, hostGrid, exec)
  ga        = boundaryArrays(hostGrid, group, exec)
  bfaces    = ga.bface
  normalDir = ga.normalDirection
  grid      = gridView(hostGrid, exec)
  nf        = nComputedFaces(hostGrid)
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return               # a face no owned cell reads has no flux row
    storeState!(F_f, f, boundaryFluxAt(bd, physics, grid, f,
                                       boundaryInteriorIsR(normalDir, ib) ? U_fR : U_fL))
  end
  return
end

@inline function boundaryFluxAt(bd, physics, grid, f, U_f)
  frame  = faceFrame(grid, f)
  uLocal = toFaceFrame(frame, physics, loadState(U_f, f, physics))
  return fromFaceFrame(frame, physics, boundaryFlux(bd, physics, uLocal,
                                                    primitives(physics, uLocal)))
end

# Under 'FaceBoundary' a ghost-state condition answers at its faces: it sets
# each face's ghost-side state to its ghost state of the state the real side
# extrapolated there, imposing the waves that enter and taking the rest from
# that state. Any other condition keeps its ghost's. 'Zerograd''s ghost is the
# cell's state, so its face's flux upwinds between the extrapolated state and
# the cell's: a wave entering there takes the cell's, where the extrapolated
# state, answering for it, grew without bound along the side of a Mach 6
# stream. A condition that imposes its flux reads the real side's state. 'U'
# and 'V' are the stage's state, which a characteristic condition reads at and
# around the cell beside its face.
evaluateBoundaryFaceState!(bd::BoundaryCondition, group, U_fL, U_fR, U, V, time, physics, grid,
                           exec) = nothing

evaluateBoundaryFaceState!(bd::GhostStateCondition, group, U_fL, U_fR, U, V, time, physics, grid,
                           exec) =
  answerAtFaces!(bd, group, U_fL, U_fR, U, V, time, physics, grid, exec)

# Whether a condition's ghost bounds the slope of the cell beside it under
# 'FaceBoundary': every ghost does, a wall's mirror and a zero gradient's copy
# alike, but the one of an opening that answers at its faces, whose condition
# speaks for the face. Unbounded toward a zero gradient, the side of a Mach 6
# stream drew a jet in through it at second order.
boundsBoundarySlope(bd::BoundaryCondition) = true
boundsBoundarySlope(bd::GhostStateCondition) = false

# Whether a condition takes the normal component off the slope of the cell
# beside it under 'FaceBoundary': a zero gradient does, its ghost holding the
# cell's state, so a slope along its normal would put at its face a jump the
# condition does not state. With one, the wake behind a cylinder started
# impulsively in a Mach 6 stream drew a jet in along its axis through the zero
# gradient downstream.
zeroesNormalSlope(bd::BoundaryCondition) = false
zeroesNormalSlope(bd::Zerograd) = true

function answerAtFaces!(bd, group, U_fL, U_fR, U, V, time, physics, hostGrid, exec)
  checkBoundarySizes(bd, physics)
  ga        = boundaryArrays(hostGrid, group, exec)
  bfaces    = ga.bface
  bcell     = ga.bcell
  normalDir = ga.normalDirection
  grid      = gridView(hostGrid, exec)
  nf        = nComputedFaces(hostGrid)
  forEachCell(exec, eachindex(bfaces)) do ib
    f = bfaces[ib]
    f <= nf || return               # a face no owned cell reads has no state
    if boundaryInteriorIsR(normalDir, ib)
      storeState!(U_fL, f, faceAnswer(bd, physics, grid, U, V, loadState(U_fR, f, physics), f,
                                      bcell[ib], normalDir[ib], time))
    else
      storeState!(U_fR, f, faceAnswer(bd, physics, grid, U, V, loadState(U_fL, f, physics), f,
                                      bcell[ib], normalDir[ib], time))
    end
  end
  return
end

# The ghost's side of a face from its real side's state there, in the frame
# the ghost fill uses, its first axis the inward normal.
@inline function faceAnswer(bd::GhostStateCondition, physics, grid::Mesh{D}, U, V, u, f, icell,
                            dir, time) where {D}
  n      = faceNormal(grid, f)
  frame  = BasisFrame(normalBasis(SmallVec(k -> n[k] * dir, Val(D)), Val(D)))
  uLocal = toFaceFrame(frame, physics, u)
  return fromFaceFrame(frame, physics, ghostState(atFaceCondition(bd, grid, f), physics, frame,
                                                  uLocal, primitives(physics, uLocal), time))
end

# A condition stated by its characteristic waves: it gives each wave entering
# the domain the normal derivative at its face that the wave's amplitude asks
# for, 'dw/dn = L/lambda', as the jump from the cell beside it, 'h L / lambda':
# to its ghost, 'h' the face's distance, and to the face, where under
# 'FaceBoundary' it answers, half that; it leaves each leaving wave as the real
# side has it at the face. Stated across the whole distance at the face, the
# relaxation of a tube's pressure ran as if at twice its rate. 'characteristicGhost(bd, physics, frame,
# uFace, vFace, uCell, vCell, h, G, t)' states the ghost in the boundary's local
# frame from the real side's state at the face and the cell's, the two the
# same in a ghost's fill; 'G' holds the gradients, in the global frame, of the
# columns of V it names ('transverseColumns') at that cell. An entering wave
# starts from the cell's state, not from the state extrapolated to the face: a
# wave entering through an extrapolated state grows without bound, as it did
# through a zero gradient, and the relaxation of a tube's pressure through such
# an outlet grew a hundredfold in 20 acoustic times. Its amplitude is a
# property of the state, so the condition keeps nothing between steps and needs
# no step: the scheme integrates the wave it states.
abstract type CharacteristicCondition <: GhostStateCondition end

transverseColumns(bd::CharacteristicCondition, physics) = ()

@inline function fillGhost!(bd::CharacteristicCondition, physics, grid::Mesh{D}, U, V, ighost,
                            icell, iface, dir, time) where {D}
  n      = faceNormal(grid, iface)
  frame  = BasisFrame(normalBasis(SmallVec(k -> n[k] * dir, Val(D)), Val(D)))
  uLocal = toFaceFrame(frame, physics, loadState(U, icell, physics))
  vLocal = primitives(physics, uLocal)
  G      = stateGradients(grid, V, icell, transverseColumns(bd, physics))
  uGhost = fromFaceFrame(frame, physics,
                         characteristicGhost(bd, physics, frame, uLocal, vLocal, uLocal, vLocal,
                                             faceDistance(grid, iface), G, time))
  storeState!(U, ighost, uGhost)
  storePrimitives!(V, ighost, primitives(physics, uGhost))
  return
end

@inline function faceAnswer(bd::CharacteristicCondition, physics, grid::Mesh{D}, U, V, u, f, icell,
                            dir, time) where {D}
  n      = faceNormal(grid, f)
  frame  = BasisFrame(normalBasis(SmallVec(k -> n[k] * dir, Val(D)), Val(D)))
  uLocal = toFaceFrame(frame, physics, u)
  uCell  = toFaceFrame(frame, physics, loadState(U, icell, physics))
  G      = stateGradients(grid, V, icell, transverseColumns(bd, physics))
  return fromFaceFrame(frame, physics,
                       characteristicGhost(bd, physics, frame, uLocal, primitives(physics, uLocal),
                                           uCell, primitives(physics, uCell),
                                           faceDistance(grid, f) / 2, G, time))
end

# The gradients of V's columns 'cols' at the cell c: least squares over the
# cells around it holding a state of their own, each weighted by the inverse
# square of its distance, a periodic ghost's value read at its image, so the
# order in which the groups fill their ghosts cannot matter. In 1D a boundary
# has no tangential direction, and the gradients are zero.
@inline stateGradients(grid::Mesh{D}, V, c, cols::Tuple{}) where {D} = ()

@inline function stateGradients(grid::Mesh{D}, V, c, cols::NTuple{N,Int}) where {D,N}
  T = eltype(V)
  z = SmallVec(k -> zero(T), Val(D))
  D == 1 && return ntuple(_ -> z, Val(N))
  cent = valueLocation(grid, c)
  M    = SmallVec(k -> zero(T), Val(D*D))
  r    = ntuple(_ -> z, Val(N))
  for cc in stencil(grid, c, WideNeighbours())
    hasRealState(grid, cc) || continue
    dx  = convert(SmallVec{D,T}, cent - valueLocation(grid, cc))
    wdx = dx / dot(dx, dx)
    M   = M + SmallVec(k -> wdx[(k-1)÷D + 1] * dx[(k-1)%D + 1], Val(D*D))
    r   = addDifferences(r, wdx, V, c, stateCell(grid, cc), cols)
  end
  detM = normalMatrixDet(M, Val(D))
  normalMatrixUsable(M, detM, Val(D)) || return ntuple(_ -> z, Val(N))
  return solveEach(M, r, Val(D))
end

# The right-hand sides with one more neighbour's weighted differences, and the
# normal equations solved for each; apart, so that no closure captures 'r' or
# 'M', which the loop reassigns.
@inline addDifferences(r, wdx, V, c, s, cols) = map((rk, col) -> rk + wdx * (V[c, col] - V[s, col]), r, cols)
@inline solveEach(M, r, ::Val{D}) where {D} = map(rk -> solveNormalEquations(M, rk, Val(D))[1], r)


# Zero gradient: U_ghost = U_interior.
ghostCoefficients(bd::Zerograd, physics, dx) = (1.0, 0.0)

"""
    FixedValue(value)

A held value at the boundary face for a physics of one variable, such as a
temperature: the ghost mirrors the cell about it, `2 value - U_c`.
"""
struct FixedValue <: BoundaryCondition
  value :: Float64
end

ghostCoefficients(bd::FixedValue, physics, dx) = (-1.0, 2 * bd.value)

"""
    ConjugateWall(; thickness, conductivity, temperature)
    ConjugateWall(; thickness, conductivity, h, farField)

A wall that conducts heat through a notional solid of `thickness`, in m, and
`conductivity`, in W/(m K), whose far side is held at `temperature`, or gives
its heat to a far field at `farField` through the coefficient `h`, in
W/(m² K). The solid stores no heat, so the heat through it is the fluid's at
the wall: `k (T_c - T_w) / d = (T_w - T_ref) / R`, `R = thickness /
conductivity`, plus `1 / h` toward a far field, `k` the conductivity beside the
wall at the wall's temperature, `T_c` the temperature of the cell beside it and
`d` the cell's distance from it. So `T_w = (T_ref + psi T_c) / (1 + psi)`,
`psi = k R / d`, and the ghost mirrors the cell about `T_w`, as at a wall held
at it. With no thickness and a held far side it is that temperature's
[`FixedValue`](@ref).

It is the condition of a heat-conduction problem, and in a flow a wall's
temperature, `NoSlipWall(temperature = ConjugateWall(...))`; an incompressible
flow's Boussinesq temperature needs its heat capacity, `Boussinesq(; cp)`.
"""
struct ConjugateWall <: BoundaryCondition
  thickness    :: Float64
  conductivity :: Float64
  h            :: Float64   # Inf where the far side's temperature is held
  outside      :: Float64   # the far side's temperature, or the far field's
end

function ConjugateWall(; thickness::Real, conductivity::Real, temperature = nothing, h = nothing,
                       farField = nothing)
  thickness >= 0 || error("ConjugateWall: the thickness cannot be negative, not ", thickness, ".")
  conductivity > 0 || error("ConjugateWall: the conductivity must be positive, not ", conductivity, ".")
  if temperature !== nothing
    (h === nothing && farField === nothing) ||
      error("ConjugateWall: the far side is held at a temperature, or gives its heat to a far ",
            "field through h; give one of the two.")
    return ConjugateWall(Float64(thickness), Float64(conductivity), Inf, Float64(temperature))
  end
  (h === nothing || farField === nothing) &&
    error("ConjugateWall: give the far side's temperature, or a heat transfer coefficient h and ",
          "the farField temperature.")
  h > 0 || error("ConjugateWall: the heat transfer coefficient must be positive, not ", h, ".")
  return ConjugateWall(Float64(thickness), Float64(conductivity), Float64(h), Float64(farField))
end

# The resistance between the wall and its far side's temperature, in m² K/W.
@inline wallResistance(w::ConjugateWall) = w.thickness / w.conductivity + 1 / w.h

# The wall's temperature from the cell's, 'Tc', at the distance 'd' from it,
# 'k' the conductivity beside the wall. With no resistance it is the far side's
# exactly.
@inline function conjugateWallTemperature(w::ConjugateWall, k, Tc, d)
  T   = typeof(Tc)
  psi = convert(T, k) * convert(T, wallResistance(w)) / convert(T, d)
  return (convert(T, w.outside) + psi * Tc) / (1 + psi)
end

# The wall's temperature where the conductivity is the fluid's at it,
# 'conductivityAt(T)': 'T = g(T)', 'g' the balance at the conductivity at 'T'.
# For a gas the slope of 'g' is small, so the passes 'T <- g(T)' converge, but
# only linearly; secant steps on the residual 'g(T) - T', from the cell's
# temperature and the first pass, take a few evaluations of the conductivity
# instead of tens. They end at a residual within rounding of the temperature,
# or where it stops falling, the conductivity's own rounding reached. With no
# resistance, or a cell at the far side's temperature, the first pass is exact
# and ends it.
const CONJUGATE_STEPS = 50

@inline function conjugateWallTemperature(w::ConjugateWall, conductivityAt::F, Tc,
                                          d) where {F<:Function}
  a  = Tc
  ga = conjugateWallTemperature(w, conductivityAt(a), Tc, d)
  b  = ga
  gb = conjugateWallTemperature(w, conductivityAt(b), Tc, d)
  for _ = 1 : CONJUGATE_STEPS
    ra, rb = ga - a, gb - b
    abs(rb) <= 4 * eps(typeof(Tc)) * abs(gb) && return gb
    abs(rb) >= abs(ra) && return ga
    c = b - rb * (b - a) / (rb - ra)
    a, ga = b, gb
    b, gb = c, conjugateWallTemperature(w, conductivityAt(c), Tc, d)
  end
  return gb
end

# A conjugate wall's relation where the conductivity 'k' is constant: the ghost
# '2 T_w - T_c', '(psi - 1) / (1 + psi) T_c + 2 T_ref / (1 + psi)', 'psi' taken
# at half the boundary-normal width 'dx'.
@inline function conjugateCoefficients(w::ConjugateWall, k, dx)
  psi = 2 * Float64(k) * wallResistance(w) / dx
  return ((psi - 1) / (1 + psi), 2 * w.outside / (1 + psi))
end

# A conjugate wall is a condition of its own for heat conduction, and a wall's
# temperature in a flow.
boundaryRefusal(::ConjugateWall, physics, grid, name) = conjugateWallRefusal(name)
conjugateWallRefusal(name) =
  "A ConjugateWall on :$name conducts heat into a temperature: it is the condition of a " *
  "heat-conduction problem, and in a flow a wall's, NoSlipWall(temperature = ConjugateWall(...))."


"""
    updateBoundary!(grid, U, V, time, physics, exec)

Apply the boundary conditions, filling every group's ghosts from `U` and `V`.
`sync!` does it for a run, after the halo and the primitives.
"""
function updateBoundary!(grid::Grid, U, V, time, physics, exec)
  # Apply boundary conditions.

  for group = values(grid.boundaryGroup)
    evaluateBoundary!(group.boundaryCondition, group, U, V, time, physics, grid, exec)
  end
end # updateBoundary!

function updateState!(grid::Grid, U, V, time, physics, ws, exec)
  # Make every cell row readable in dependency order:
  #
  #   HALO      a real cell owned by another rank      <- exchange
  #   INTERIOR  this rank's own cells                  <- derived from U
  #   GHOST     a boundary-condition slot, not a cell  <- from the BC
  #
  # Exchange first because halo primitives depend on the received values.

  exchangeHalo!(grid, U, ws, exec)
  updatePrimitives!(physics, U, V, notGhostMask(grid, exec), exec)
  updateBoundary!(grid, U, V, time, physics, exec)
  return
end # updateState!

# The one relation in the codebase that names a cell other than the ghost's own
# interior neighbour, which is why it is stated as a 'ghostRelation' rather than
# through 'ghostCoefficients'. The ghost IS the cell across the domain, so the
# weight is one and there is no constant term. Stating it here rather than as a
# ghost fill of its own gives a periodic mesh the other two forms, the sparse
# ghost row and the matrix-free one, which an implicit solve needs.
@inline ghostRelation(::Periodic, physics, grid, icell, ighost, dx) =
  GhostRelation(periodicImage(grid, ighost), 1.0, 0.0)
