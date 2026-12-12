# Cell-gradient algorithms selected by dispatch on GradientScheme.
# The implementation uses only the Grid{D} interface.

"""
    LeastSquares(kind)

The cell gradient by least squares over the neighbours `kind`, `FaceNeighbours()`,
`CornerNeighbours()` or `WideNeighbours()`, through the normal equations. It is
exact for a linear field on any mesh whose stencil spans every direction,
refined and cut ones included, measured from each cell's `valueLocation`.
"""
struct LeastSquares{K<:StencilKind} <: GradientScheme
  stencil :: K
end

"""
    WeightedLeastSquares(kind)

`LeastSquares` with each neighbour weighted by the inverse square of its
distance, so each counts as a difference quotient alike. Exact where
`LeastSquares` is; on a long thin cell it holds the derivative across the short
side, which the unweighted fit lets the neighbours along the long side spoil
with the field's curvature there.
"""
struct WeightedLeastSquares{K<:StencilKind} <: GradientScheme
  stencil :: K
end

const AnyLeastSquares = Union{LeastSquares,WeightedLeastSquares}

# A neighbour's offset as it enters the normal equations' right-hand sides and
# the matrix's first factor: itself, or scaled by its weight.
@inline weightedOffset(::LeastSquares, dx) = dx
@inline weightedOffset(::WeightedLeastSquares, dx) = dx / dot(dx, dx)

"""
    GreenGauss()

The cell gradient by the divergence theorem, from the faces' mean values. It
allocates nothing, but is exact for a linear field only where each face's
centroid lies midway between its cells': at a refinement boundary it is wrong at
every resolution.
"""
struct GreenGauss <: GradientScheme end

# Number of adjacency-closure steps read by a gradient. There is no default
# because this value determines the required halo depth.
gradientReach(gs::GradientScheme) =
  error("gradientReach is not defined for ", typeof(gs), ". A gradient scheme ",
        "must declare how far it reads, or an equation using it cannot be ",
        "given a halo deep enough.")

@inline gradientReach(gs::AnyLeastSquares) = stencilReach(gs.stencil)
@inline gradientReach(::GreenGauss)     = 1   # the face neighbour, and no more

"""
    grad(gs, grid, U, exec = SerialExec(); cells, neighbours = nothing)

The gradient of `U` by the scheme `gs` and its failure record: a matrix
`(nCells, D)` for a vector `U`, an array `(nCells, nVars, D)` for a matrix, one
pass over the stencils for every column. `cells` is where it is computed, the
cells that are not ghosts by default, and `neighbours` a mask of the stencil
members it may read, such as `realStateMask(grid)`.
"""
grad(gs::GradientScheme, hostGrid::Grid{D}, U::AbstractVector,
     exec::ExecutionBackend = SerialExec(); kw...) where {D} =
  grad!(zeros(eltype(U), hostGrid.nCells, D), gs, hostGrid, U, exec; kw...)
grad(gs::GradientScheme, hostGrid::Grid{D}, U::AbstractMatrix,
     exec::ExecutionBackend = SerialExec(); kw...) where {D} =
  grad!(zeros(eltype(U), hostGrid.nCells, size(U, 2), D), gs, hostGrid, U, exec; kw...)

# Whether a cell's normal-equation matrix can be solved. The scale is
# (trace(M)/D)^D, so the test does not depend on mesh spacing. The threshold is
# 1e-10 of the scale, or a hundred ulps where that is below the determinant's
# own rounding, as it is in Float32. The test is written
# as a product rather than '^D' because '^' with an integer reaches 'pow', the
# one operation here that IEEE-754 does not pin -- and a BRANCH on an unpinned
# value can take a different arm on a different backend, which is a large
# difference rather than a small one. One definition, because the three callers
# have to agree on which cells have a singular stencil.
@inline function normalMatrixUsable(M, detM, ::Val{D}) where {D}
  z   = zero(M[1])
  trM = z
  for d = 1 : D
    trM += M[(d-1)*D + d]
  end
  scale = one(z)
  for d = 1 : D
    scale *= trM / D
  end
  return abs(detM) > max(oftype(z, 1e-10), 100 * eps(typeof(z))) * scale
end

# The determinant alone, for a caller that tests M before it has a right-hand
# side. 'solveNormalEquations' computes detM from M and nothing else, so this is
# the same number the solve reports.
@inline normalMatrixDet(M, ::Val{D}) where {D} =
  solveNormalEquations(M, SmallVec(k -> zero(M[1]), Val(D)), Val(D))[2]

# 'neighbours', a cell mask, leaves out the stencil members it rejects: a term
# that must not read a ghost's value differentiates over real cells alone.
@inline usableNeighbour(::Nothing, cc) = true
@inline usableNeighbour(mask, cc) = mask[cc]

# Whether the mesh's stencils are too small for any gradient, so there is
# nothing to compute: an error if a cell this call visits needs one. A rank
# entirely inside an embedded body can legitimately have no neighbourhoods.
noGradientStencil(gs::GradientScheme, hostGrid, cells, ::Val{D}) where {D} = false

function noGradientStencil(gs::AnyLeastSquares, hostGrid, cells, ::Val{D}) where {D}
  m_max = maxStencilSize(hostGrid, gs.stencil)
  m_max >= D && return false
  any(c -> cells[c], 1:hostGrid.nCells) &&
    error("Stencil ", gs.stencil, " is too small for ", D, "D gradient: ",
          "largest stencil has size $m_max.")
  return true
end

# A gradient scheme's arithmetic at one cell of one variable's column U: the
# gradient, and for a scheme that solves a system its determinant and whether it
# could be solved. The single-variable 'grad!' and the looped form of the matrix
# one both take it, so they agree bit for bit.
#
# Least squares through normal equations, forming only a D x D system;
# docs/src/developer/execution.md has the tradeoff against QR. The value lives
# at 'valueLocation', the fluid centroid of a cut cell. The offsets are the
# mesh's differences, taken in the state's float type. The stencil is read
# rather than copied out: a 'CartesianGrid' answers with a stack-allocated
# 'SmallVec' of compile-time size and a face-based grid with a view of its
# stored CSR row, so nothing is allocated. An empty stencil leaves M at zero,
# which the singularity test records as a failure rather than raising.
@inline function gradientAtCell(gs::AnyLeastSquares, grid, U::AbstractVector{T}, c, neighbours,
                                faces, ::Val{D}) where {T,D}
  z      = zero(T)
  cent_c = valueLocation(grid, c)
  M = SmallVec(k -> z, Val(D*D))
  r = SmallVec(k -> z, Val(D))

  for cc in stencil(grid, c, gs.stencil)
    usableNeighbour(neighbours, cc) || continue
    dx  = convert(SmallVec{D,T}, cent_c - valueLocation(grid, cc))
    wdx = weightedOffset(gs, dx)
    du  = U[c] - U[cc]
    M   = M + SmallVec(k -> wdx[(k-1)÷D + 1] * dx[(k-1)%D + 1], Val(D*D))   # w dx*dx'
    r   = r + wdx * du
  end
  M, r = statedFaceTerms(faces, gs, grid, U, c, cent_c, M, r, Val(D))

  x, detM = solveNormalEquations(M, r, Val(D))
  return x, detM, normalMatrixUsable(M, detM, Val(D))
end

"""
    grad!(G, gs, grid, U, exec = SerialExec(); cells, neighbours = nothing)

`grad` written into `G`, which it returns with the failure record.
"""
function grad!(Gout, gs::AnyLeastSquares, hostGrid::Grid{D}, U::AbstractVector{T},
               exec::ExecutionBackend = SerialExec();
               cells=notGhostMask(hostGrid, exec), neighbours=nothing,
               faces=nothing) where {D,T}
  z = zero(T)
  noGradientStencil(gs, hostGrid, cells, Val(D)) && return Gout, SolverFailure()

  grid = gridView(hostGrid, exec)

  # 'cells' limits work to gradients that will be read. A singular stencil
  # gives zero, and its failure is recorded for a collective check.
  fail = reduceChunks(mergeFailure, SolverFailure(), exec, hostGrid.nCells) do lo, hi, _

    chunkFail = SolverFailure()

    for c = lo : hi

      if !cells[c] continue end

      x, detM, usable = gradientAtCell(gs, grid, U, c, neighbours, faces, Val(D))
      if !usable
        chunkFail = recordFailure(chunkFail, SINGULAR_GRADIENT, c, detM)
        for d = 1 : D
          Gout[c,d] = z
        end
      else
        for d = 1 : D
          Gout[c,d] = x[d]
        end
      end

    end

    return chunkFail
  end # chunk

  return Gout, fail
end # grad

# A cell's faces where a condition states the value ('faces', a mask by face),
# each a neighbour at its centroid holding the mean of the cell and its ghost,
# which is that value. Without them a boundary cell's fit is one-sided.
@inline statedFaceTerms(::Nothing, gs, grid, U, c, cent_c, M, r, ::Val{D}) where {D} = M, r

@inline function statedFaceTerms(stated::AbstractVector{Bool}, gs, grid, U::AbstractVector{T},
                                 c, cent_c, M, r, ::Val{D}) where {T,D}
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    stated[f] || continue
    g   = LCell(grid, f) + RCell(grid, f) - c
    dx  = convert(SmallVec{D,T}, cent_c - faceCentroid(grid, f))
    wdx = weightedOffset(gs, dx)
    M   = M + SmallVec(k -> wdx[(k-1)÷D + 1] * dx[(k-1)%D + 1], Val(D*D))
    r   = r + wdx * ((U[c] - U[g]) / 2)
  end
  return M, r
end

# Scratch for a fused gradient: one right-hand side per chunk, of nv*D
# entries. 'nv' is a RUN-TIME value, so it cannot size a 'SmallVec' the way D
# does, and the accumulation has to live in memory somewhere. On a host each
# chunk's block is contiguous: accumulating straight into G[c,v,d] strides by
# nCells between the nv*D entries of one cell, which is slower than not fusing
# at all (docs/src/developer/execution.md, *One gradient for several
# variables*). On a device the chunks' entries lie side by side, the backend's
# 'scratchLayout', so a warp's work items read one stretch of memory.
#
# It is the arena's when the caller has one, because a host array is not a
# kernel argument; the sizes are nv*D by the chunk count, a device's at most
# 65 536 ('scratchReduceItems').
@inline gradScratch(ws, lay, ::Type{T}, nrhs::Integer, nch::Integer) where {T} =
  ws === nothing ? zeros(T, nrhs, nch) : chunkScratch!(ws, lay, nrhs, nch)

# The gradient of every column of U, into G[cell, variable, direction] -- the
# shape a slope field already has, so 'buildSlopes!' and '_prolongationSlopes'
# hand their own 'slope' array in and let the limiter scale it in place.
#
# One traversal of the stencil can serve every variable, since the stencil walk,
# the separation vectors and the normal matrix do not depend on the variable. The
# saving is the GEOMETRY, which only a mesh that computes it has much of, and the
# cost is reading nv columns of U at each neighbour where a single variable reads
# one. So the traversal is fused where the geometry is computed and looped where
# it is stored ('computedGeometry'), decided here rather than at the call sites,
# so 'buildSlopes!' has one path whatever mesh it is given. The measurements are
# in docs/src/developer/execution.md (*One gradient for several variables*).
function grad!(Gout, gs::GradientScheme, hostGrid::Grid{D}, U::AbstractMatrix,
               exec::ExecutionBackend = SerialExec();
               cells=notGhostMask(hostGrid, exec), ws=nothing, neighbours=nothing) where {D}
  return computedGeometry(hostGrid) ?
         gradFused!(Gout, gs, hostGrid, U, exec, cells, ws, neighbours) :
         gradLooped!(Gout, gs, hostGrid, U, exec, cells, neighbours)
end

# One launch for every column: each chunk of cells takes the variables one after
# another, each column with the single-variable arithmetic ('gradientAtCell'),
# so a serial host sweeps one column at a time as a call per variable did, as
# fast, and the gradients are bit for bit the same. Always correct, whatever
# the scheme and whatever the mesh, so it is both the answer for a grid that
# stores its geometry and the fallback for a scheme that has no fused traversal
# of its own -- which makes fusing an optimisation rather than something a new
# 'GradientScheme' has to supply before it works. A launch per variable cost a
# device a launch each, and a wait each for a scheme that can fail; a scheme
# that cannot ('gradientMayFail') takes no reduction, so no wait.
function gradLooped!(Gout, gs::GradientScheme, hostGrid::Grid{D}, U::AbstractMatrix,
                     exec::ExecutionBackend, cells, neighbours = nothing) where {D}
  noGradientStencil(gs, hostGrid, cells, Val(D)) && return Gout, SolverFailure()

  grid = gridView(hostGrid, exec)

  if gradientMayFail(gs)
    fail = reduceChunks(mergeFailure, SolverFailure(), exec, hostGrid.nCells) do lo, hi, _
      return gradientsOnCells!(Gout, gs, grid, U, lo, hi, cells, neighbours, Val(D))
    end
    return Gout, fail
  end

  forEachChunk(exec, hostGrid.nCells) do lo, hi, _
    gradientsOnCells!(Gout, gs, grid, U, lo, hi, cells, neighbours, Val(D))
  end
  return Gout, SolverFailure()
end

# Every variable's gradient on the cells lo:hi into Gout[c, v, :], zero where
# the scheme could not solve, and the failure record with each such variable
# recorded, as a call per variable recorded it.
@inline function gradientsOnCells!(Gout, gs, grid, U::AbstractMatrix{T}, lo, hi, cells,
                                   neighbours, ::Val{D}) where {T,D}
  fail = SolverFailure()
  for v = 1 : size(U, 2)
    Uv = view(U, :, v)
    for c = lo : hi
      if !cells[c] continue end
      x, detM, usable = gradientAtCell(gs, grid, Uv, c, neighbours, nothing, Val(D))
      if !usable
        fail = recordFailure(fail, SINGULAR_GRADIENT, c, detM)
      end
      for d = 1 : D
        Gout[c,v,d] = usable ? x[d] : zero(T)
      end
    end
  end
  return fail
end

# Whether a scheme's gradient can fail at a cell: least squares solves a system
# a degenerate stencil makes singular; a sum over faces or along axes cannot.
@inline gradientMayFail(::GradientScheme)  = false
@inline gradientMayFail(::AnyLeastSquares) = true

@inline gradFused!(Gout, gs::GradientScheme, hostGrid::Grid, U::AbstractMatrix,
                   exec::ExecutionBackend, cells, ws, neighbours = nothing) =
  gradLooped!(Gout, gs, hostGrid, U, exec, cells, neighbours)

# The fused traversal. The single-variable 'grad' above keeps its 'SmallVec' and
# is not written in terms of this one: it is what the corrected face gradient
# calls per variable on the implicit hot path, where a right-hand side in
# registers is the point.
function gradFused!(Gout, gs::AnyLeastSquares, hostGrid::Grid{D}, U::AbstractMatrix{T},
                    exec::ExecutionBackend, cells, ws, neighbours = nothing) where {D,T}

  z  = zero(T)
  nv = size(U, 2)
  noGradientStencil(gs, hostGrid, cells, Val(D)) && return Gout, SolverFailure()

  grid = gridView(hostGrid, exec)

  # A chunk's right-hand sides side by side with the other chunks' on a
  # device, so neighbouring work items read and write one stretch of memory.
  # The reduction is over the backend's items for a reduction holding scratch,
  # each covering its share of the cells: on a host each item is a cell, and a
  # device's items are fewer than its cells where the cells are many.
  nc     = hostGrid.nCells
  items  = scratchReduceItems(exec, nc)
  wsMark = ws === nothing ? nothing : mark!(ws)
  lay    = ws === nothing ? ChunkColumns() : scratchLayout(exec)
  rhs    = gradScratch(ws, lay, T, nv*D, nReduceChunks(exec, items, SolverFailure))

  fail = reduceChunks(mergeFailure, SolverFailure(), exec, items) do lo, hi, ichunk

    chunkFail = SolverFailure()
    r = chunkSlice(rhs, lay, ichunk)
    cLo, _ = chunkBounds(nc, items, lo)
    _, cHi = chunkBounds(nc, items, hi)

    for c = cLo : cHi

      if !cells[c] continue end

      cent_c = valueLocation(grid, c)
      M = SmallVec(k -> z, Val(D*D))
      for k = 1 : nv*D
        r[k] = z
      end

      for cc in stencil(grid, c, gs.stencil)
        usableNeighbour(neighbours, cc) || continue
        dx  = convert(SmallVec{D,T}, cent_c - valueLocation(grid, cc))
        wdx = weightedOffset(gs, dx)
        M   = M + SmallVec(k -> wdx[(k-1)÷D + 1] * dx[(k-1)%D + 1], Val(D*D))   # w dx*dx'
        for v = 1 : nv
          du = U[c,v] - U[cc,v]
          for d = 1 : D
            r[(v-1)*D + d] = r[(v-1)*D + d] + wdx[d] * du
          end
        end
      end

      # One decision for every variable, because the test reads M alone. The
      # single-variable form repeated it per call and got the same answer nv
      # times, so a fused failure names the same cells and counts them once.
      detM = normalMatrixDet(M, Val(D))
      if !normalMatrixUsable(M, detM, Val(D))
        chunkFail = recordFailure(chunkFail, SINGULAR_GRADIENT, c, detM)
        for v = 1 : nv
          for d = 1 : D
            Gout[c,v,d] = z
          end
        end
      else
        for v = 1 : nv
          b    = SmallVec(d -> r[(v-1)*D + d], Val(D))
          x, _ = solveNormalEquations(M, b, Val(D))
          for d = 1 : D
            Gout[c,v,d] = x[d]
          end
        end
      end

    end

    return chunkFail
  end # chunk

  wsMark === nothing || release!(ws, wsMark)

  return Gout, fail
end # gradFused! (LeastSquares)

# Solve M*x = r in closed form and return (x, det(M)). M is stored row-major;
# the general expressions are retained for clarity because D is at most 3.

@inline function solveNormalEquations(M, r, ::Val{1})
  detM = M[1]
  return SmallVec(r[1] / detM), detM
end

@inline function solveNormalEquations(M, r, ::Val{2})
  detM = M[1]*M[4] - M[2]*M[3]
  x1   = ( r[1]*M[4] - M[2]*r[2] ) / detM
  x2   = ( M[1]*r[2] - M[3]*r[1] ) / detM
  return SmallVec(x1, x2), detM
end

@inline function solveNormalEquations(M, r, ::Val{3})
  # Form the cofactors, then compute x = adj(M)*r/det.
  c11 = M[5]*M[9] - M[6]*M[8]
  c12 = M[6]*M[7] - M[4]*M[9]
  c13 = M[4]*M[8] - M[5]*M[7]
  c21 = M[3]*M[8] - M[2]*M[9]
  c22 = M[1]*M[9] - M[3]*M[7]
  c23 = M[2]*M[7] - M[1]*M[8]
  c31 = M[2]*M[6] - M[3]*M[5]
  c32 = M[3]*M[4] - M[1]*M[6]
  c33 = M[1]*M[5] - M[2]*M[4]

  detM = M[1]*c11 + M[2]*c12 + M[3]*c13
  x1   = ( c11*r[1] + c21*r[2] + c31*r[3] ) / detM
  x2   = ( c12*r[1] + c22*r[2] + c32*r[3] ) / detM
  x3   = ( c13*r[1] + c23*r[2] + c33*r[3] ) / detM
  return SmallVec(x1, x2, x3), detM
end

# Green-Gauss gradient.

function grad!(Gout, ::GreenGauss, hostGrid::Grid{D}, U::AbstractVector{T},
               exec::ExecutionBackend = SerialExec();
               cells=notGhostMask(hostGrid, exec), neighbours=nothing,
               faces=nothing) where {D,T}
  # Apply the divergence theorem over the cell's faces. A condition's face takes
  # the mean of the cell and its ghost already, so stated 'faces' add nothing.
  #
  # This scheme needs no stencil or boundary special case. Ghost cells hold the
  # boundary state, and cut-cell wall faces enter the same face sum. It reads
  # only what is across a face, which a condition always fills, so it has no
  # use for 'neighbours'.

  grid = gridView(hostGrid, exec)

  forEachCell(exec, 1:hostGrid.nCells) do c
    if !cells[c]
      return
    end
    g, _, _ = gradientAtCell(GreenGauss(), grid, U, c, neighbours, faces, Val(D))
    for d = 1 : D
      Gout[c,d] = g[d]
    end
  end

  # No system is solved, so there is no singularity failure.
  return Gout, SolverFailure()
end # grad (GreenGauss)

@inline function gradientAtCell(::GreenGauss, grid, U::AbstractVector{T}, c, neighbours, faces,
                                ::Val{D}) where {T,D}
  z   = zero(T)
  acc = SmallVec(k -> z, Val(D))
  for i = 1 : nCellFaces(grid, c)
    f, sgn = cellFace(grid, c, i)
    Uf     = oftype(z, 0.5) * (U[LCell(grid, f)] + U[RCell(grid, f)])
    A      = convert(T, faceArea(grid, f))
    n      = convert(SmallVec{D,T}, faceNormal(grid, f))
    acc    = acc + SmallVec(d -> (-sgn) * A * n[d] * Uf, Val(D))
  end
  V = convert(T, cellVolume(grid, c))
  return acc / V, z, true
end

# Green-Gauss fused: one pass over each cell's faces for every variable. There
# is no stencil and no matrix here, but the face geometry -- the area, the
# normal and the two cell indices -- is the same for every variable. It
# accumulates through the same contiguous per-chunk scratch as the least-squares
# form, and for the same reason. There is no reduction, so this is the chunked
# WORK loop, which carries its chunk index.
function gradFused!(Gout, ::GreenGauss, hostGrid::Grid{D}, U::AbstractMatrix{T},
                    exec::ExecutionBackend, cells, ws, neighbours = nothing) where {D,T}

  z  = zero(T)
  nv = size(U, 2)

  grid = gridView(hostGrid, exec)

  wsMark = ws === nothing ? nothing : mark!(ws)
  lay    = ws === nothing ? ChunkColumns() : scratchLayout(exec)
  scr    = gradScratch(ws, lay, T, nv*D, nChunks(exec, hostGrid.nCells))

  forEachChunk(exec, hostGrid.nCells) do lo, hi, ichunk
    acc = chunkSlice(scr, lay, ichunk)
    for c = lo : hi

      if !cells[c] continue end

      for k = 1 : nv*D
        acc[k] = z
      end

      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        cL, cR = LCell(grid, f), RCell(grid, f)
        A      = convert(T, faceArea(grid, f))
        n      = convert(SmallVec{D,T}, faceNormal(grid, f))
        for v = 1 : nv
          Uf = oftype(z, 0.5) * (U[cL,v] + U[cR,v])
          for d = 1 : D
            acc[(v-1)*D + d] = acc[(v-1)*D + d] + (-sgn) * A * n[d] * Uf
          end
        end
      end

      V = convert(T, cellVolume(grid, c))
      for v = 1 : nv
        for d = 1 : D
          Gout[c,v,d] = acc[(v-1)*D + d] / V
        end
      end
    end
  end

  wsMark === nothing || release!(ws, wsMark)

  return Gout, SolverFailure()
end # gradFused! (GreenGauss)

# The least-squares gradient is LINEAR in the field, and an implicit matrix needs
# its WEIGHTS rather than its value. With 'M' the normal-equation matrix
# of a cell's stencil and 'dx' one stencil offset,
#
#   G[c,:] = sum over the stencil of (M \ dx_cc) * (U[c] - U[cc])
#
# so the same 'solveNormalEquations' that produced the gradient produces each
# weight, with the offset in place of the right-hand side. It is read once per
# assembly and never per step, so it allocates and is host code; the singular
# case returns no weights, which is the zero gradient 'grad' records there.
# 'neighbours' leaves out the stencil members 'grad!''s does.
function gradientWeights(gs::AnyLeastSquares, hostGrid::Grid{D},
                         c::Int, ::Type{T} = Float64; neighbours = nothing) where {D,T}
  grid   = gridView(hostGrid)
  z      = zero(T)
  cent_c = valueLocation(grid, c)

  M = SmallVec(k -> z, Val(D*D))
  n = 0
  for cc in stencil(grid, c, gs.stencil)
    usableNeighbour(neighbours, cc) || continue
    dx  = cent_c - valueLocation(grid, cc)
    wdx = weightedOffset(gs, dx)
    M   = M + SmallVec(k -> wdx[(k-1)÷D + 1] * dx[(k-1)%D + 1], Val(D*D))
    n  += 1
  end

  out = Tuple{Int,SmallVec{D,T}}[]
  n < D && return out

  # 'grad''s own degeneracy test, so the two agree on which cells have one.
  normalMatrixUsable(M, normalMatrixDet(M, Val(D)), Val(D)) || return out

  for cc in stencil(grid, c, gs.stencil)
    usableNeighbour(neighbours, cc) || continue
    dx   = cent_c - valueLocation(grid, cc)
    a, _ = solveNormalEquations(M, weightedOffset(gs, dx), Val(D))
    push!(out, (Int(cc), a))
  end
  return out
end

gradientWeights(gs::GradientScheme, hostGrid::Grid, c::Int, ::Type = Float64;
                neighbours = nothing) =
  error("A wide matrix needs the cell gradient's weights, which ", nameof(typeof(gs)),
        " does not state; build the face gradient with LeastSquares.")

# Split the face-normal gradient into a two-point term and a correction.
# An implicit matrix can carry the two-point weight but not the correction.

# A floor of 1e-3 allows up to 89.94 degrees between d and n.
const MIN_ORTHOGONALITY = 1.0e-3

struct FaceGradient{T}
  w    :: T             # multiplies (phi_R - phi_L): the two-point, implicit half
  corr :: T             # the rest, from the interpolated cell gradient
end

# Complete normal derivative for callers that do not need the split.
@inline normalDerivative(fg::FaceGradient, dphi) = fg.w * dphi + fg.corr

# The split's GEOMETRY, with no field in it: 'w' multiplies (phi_R - phi_L) and
# 't' is the direction the interpolated cell gradient is projected onto. An
# assembly needs these and the gradient's weights where an apply needs the
# gradient's value, so both go through one implementation. It is
# computed in the mesh's float type and returned in T.
@inline function faceGradientGeometry(grid::GridOrView{D},
                                      f::Int, ::Type{T}) where {D,T}
  cL, cR = LCell(grid, f), RCell(grid, f)
  n      = faceNormal(grid, f)
  d      = valueLocation(grid, cR) - valueLocation(grid, cL)

  dn = zero(eltype(d))
  for k = 1:D
    dn += d[k] * n[k]
  end

  # Floor d.n because a sliver's fluid centroid can make it nearly zero. This
  # gives a large finite conductance instead of NaN.
  dd = zero(eltype(d))
  for k = 1:D
    dd += d[k] * d[k]
  end
  dmin = MIN_ORTHOGONALITY * sqrt(dd)
  # Assigned once and never reassigned, because the closure below captures it
  # and a name written in two branches is boxed wherever a closure reads it.
  dnf  = abs(dn) < dmin ? copysign(dmin, dn == 0 ? one(dn) : dn) : dn

  w = one(dnf) / dnf
  # The direction the two-point term omits, written as the scaled tangential
  # residual rather than as 'n - d*w'. The two are one expression apart and the
  # same number up to rounding, and this one is exactly the zero vector on an
  # axis-aligned face whatever the mesh's coordinates: 'dn*n[k] - d[k]' cancels
  # exactly there, where 'n[k] - d[k]*w' leaves whatever '1 - d*(1/d)' happens
  # to be. It is also the stable form -- a small difference computed directly
  # instead of two quantities of order one subtracted.
  return convert(T, w), convert(SmallVec{D,T}, SmallVec(k -> (dnf * n[k] - d[k]) * w, Val(D)))
end

"""
    faceGradient(grid, f, G)

The normal derivative at face `f` of a field whose cell gradients are `G`, split
as `fg.w (phi_R - phi_L) + fg.corr`: the two-point part, which an implicit matrix
row holds, and the correction from the cells' gradients. The split is the
over-relaxed one, exact for a linear field on any mesh, and the correction is
exactly zero where the line between the cells is normal to the face.
"""
@inline function faceGradient(grid::GridOrView{D}, f::Int, G) where {D}
  cL, cR = LCell(grid, f), RCell(grid, f)
  w, t   = faceGradientGeometry(grid, f, eltype(G))

  # Project the interpolated cell gradient onto the part the two-point term omits.
  corr = zero(eltype(G))
  for k = 1:D
    corr += (G[cL,k] + G[cR,k]) / 2 * t[k]
  end

  return FaceGradient(w, corr)
end

# The cell whose gradient stands for 'c' at a face: 'c' itself where one is
# computed, the cell a periodic ghost is the image of, whose state it holds, and
# none (0) for any other ghost.
@inline function gradientCell(grid, c)
  cellNeedsGradient(grid, c) && return c
  p = periodicImage(grid, c)
  return p != 0 && cellNeedsGradient(grid, p) ? p : 0
end

# The weight of L's value in the linear interpolation to face f, from the
# distances along the face normal of the two values' locations: the share of
# the distance on the R side. Applied as 'xR + g (xL - xR)', it leaves a uniform
# field exact.
@inline function interpolationWeight(grid, f, cL, cR)
  n  = faceNormal(grid, f)
  xf = faceCentroid(grid, f)
  dL = dot(xf - valueLocation(grid, cL), n)
  dR = dot(valueLocation(grid, cR) - xf, n)
  return dR / (dL + dR)
end

# The whole gradient of variable 'v' at a face, for a term that needs its
# tangential part as well as its normal one, as a viscous stress does: the mean
# of the two cells' gradients with its normal component replaced by the face's
# own normal derivative,
#     grad_f = Gbar + (dphi_dn - Gbar.n) n,
# which anchors it to the two values across the face. 'gL' and 'gR' are the
# cells whose gradients stand for the two sides ('gradientCell'). Where both
# sides have one the normal derivative is the corrected one, so the vector is
# exact for a linear field wherever 'faceGradient' is. A condition's ghost has
# none: at its face the interior cell's gradient stands for the mean, which is
# first order there, and the normal derivative is the two-point difference
# across the ghost the condition filled, over 'gradientDistance'. 'G' is
# '(cell, variable, direction)'.
@inline function faceGradientVector(grid::GridOrView{D}, f::Int, G::AbstractArray{T,3}, v::Int,
                                    phiL, phiR, gL::Int, gR::Int) where {D,T}
  n = convert(SmallVec{D,T}, faceNormal(grid, f))
  if gL > 0 && gR > 0
    w, t = faceGradientGeometry(grid, f, T)
    Gbar = SmallVec(k -> (G[gL,v,k] + G[gR,v,k]) / 2, Val(D))
    dn   = w * (phiR - phiL) + dot(Gbar, t)
  else
    # A face with no gradient on either side is one no owned cell reads, which
    # the box computes all the same: any row will do.
    g    = gL > 0 ? gL : gR > 0 ? gR : LCell(grid, f)
    Gbar = SmallVec(k -> G[g,v,k], Val(D))
    dn   = (phiR - phiL) / convert(T, gradientDistance(grid, f))
  end
  return Gbar + (dn - dot(Gbar, n)) * n
end

"""
    Uncorrected()

The gradient at a face as the two-point difference across it, over the
distance between the cells. Second order where the line between the cells is
normal to the face; the default, since on such a mesh a correction is zero and
costs an implicit step many times as much.
"""
struct Uncorrected <: FaceGradientScheme end

"""
    Corrected(; gradient = LeastSquares(WideNeighbours()))

The gradient at a face as the two-point difference plus the part it misses
where the line between the cells is not normal to the face, from the cells'
`gradient`; over-relaxed, and exact for a linear field on any mesh. A transport
model needs it, and diffusion and PISO stay second order with it on refined,
cut and skewed meshes. On an axis-aligned face the correction is exactly zero.
"""
struct Corrected{GS <: GradientScheme} <: FaceGradientScheme
  gradient :: GS
end

Corrected(; gradient = LeastSquares(WideNeighbours())) = Corrected(gradient)

# Whether a face-gradient scheme reads cell gradients and how far they reach.
# There is no default because an undeclared gradient can create a shallow halo.
computesGradient(fg::FaceGradientScheme) =
  error("computesGradient is not defined for ", typeof(fg), ". A face-gradient ",
        "scheme must declare whether it reads a cell gradient, or the halo ",
        "cannot be checked against what the operator reads.")

gradientReach(fg::FaceGradientScheme) =
  error("gradientReach is not defined for ", typeof(fg), ". A face-gradient ",
        "scheme that reads a cell gradient must declare how far that gradient ",
        "reaches.")

@inline computesGradient(::Uncorrected) = false
@inline computesGradient(::Corrected)   = true

@inline gradientReach(fg::Corrected) = gradientReach(fg.gradient)

# Cell-gradient scheme used where a correction reads one.
@inline gradientScheme(fg::Corrected) = fg.gradient

"""
    CentralFace(order)

On a box that is not graded, the face-normal derivative of order 4 or 6 from
the cells along the face's normal [Gustafsson1975](@cite):
`(15 (u_R - u_L) - (u_RR - u_LL)) / 12h` at fourth order. A face whose
stencil would reach past a cell holding a state takes the widest that fits,
down to the two-point difference beside a condition, a closure two orders lower,
so a slab between held temperatures converges at third order. Its two-point part is what an assembled matrix
holds, the rest the matrix-free apply's. The explicit step is 3/4 or 45/68 of
the two-point one. Any other mesh, and PISO, refuse it.
"""
struct CentralFace{O} <: FaceGradientScheme end

function CentralFace(order::Integer)
  order in (4, 6) ||
    error("CentralFace: order 4 or 6. The two-point difference, order 2, is Uncorrected().")
  return CentralFace{Int(order)}()
end

"""
    CentralDifference(order)

On a box, the cell gradient of order 2, 4, 6 or 8 by central differences along
each axis, `(u_+1 - u_-1)/2h` at second order, narrower where the cells run
out, one-sided beside a cell it may not read. The finite-difference space's
transport terms take it, and so does `CentralFace`'s tangential part.
"""
struct CentralDifference{O} <: GradientScheme end

function CentralDifference(order::Integer)
  order in (2, 4, 6, 8) || error("CentralDifference: order 2, 4, 6 or 8.")
  return CentralDifference{Int(order)}()
end

@inline computesGradient(::CentralFace) = false
@inline gradientReach(::CentralFace)    = 0
@inline gradientReach(::CentralDifference{O}) where {O} = O ÷ 2

# How many cells past a face's own two its gradient reads along the normal, and
# whether it carries more than the two-point difference an assembled matrix
# holds. There is no default, for the halo's sake.
faceReach(fg::FaceGradientScheme) =
  error("faceReach is not defined for ", typeof(fg), ". A face-gradient scheme must ",
        "declare how far past its face's two cells it reads.")
@inline faceReach(::Uncorrected)           = 0
@inline faceReach(::Corrected)             = 0
@inline faceReach(::CentralFace{O}) where {O} = O ÷ 2 - 1
@inline carriesCorrection(fg::FaceGradientScheme) = computesGradient(fg)
@inline carriesCorrection(::CentralFace)   = true

# Why a gradient or a face gradient cannot run on a mesh, or nothing: the
# central ones read cells along an axis, which only the box lines up.
gradientRefusal(::GradientScheme, grid) = nothing
gradientRefusal(gs::CentralDifference, grid::CartesianGrid) =
  uniformBox(grid) ? nothing : gradedBoxRefusal(stableName(gs))
gradientRefusal(gs::CentralDifference, grid) =
  "$(stableName(gs)) reads cells along each axis, which only the box lines up; on this " *
  "mesh use Oblique.LeastSquares(Oblique.WideNeighbours())."
faceGradientRefusal(::FaceGradientScheme, grid) = nothing
faceGradientRefusal(fg::Corrected, grid) = gradientRefusal(fg.gradient, grid)
faceGradientRefusal(fg::CentralFace, grid::CartesianGrid) =
  uniformBox(grid) ? nothing : gradedBoxRefusal(stableName(fg))
faceGradientRefusal(fg::CentralFace, grid) =
  "$(stableName(fg)) reads cells along a face's normal, which only the box lines up; on " *
  "this mesh use faceGradient = Oblique.Corrected()."

# The explicit Fourier limit's share under a face gradient: the largest
# eigenvalue of the fourth-order Laplacian is 4/3 of the two-point one's, of the
# sixth-order one 68/45.
@inline fourierFactor(::FaceGradientScheme) = 1.0
@inline fourierFactor(::CentralFace{4})     = 3 / 4
@inline fourierFactor(::CentralFace{6})     = 45 / 68

# How far a central face stencil fits at face f of the box: the most cells past
# L and R along the normal, at most 'O/2 - 1', that the box holds and that hold a
# state of their own, and none if L or R does not.
@inline centralReach(::CentralFace{O}, grid::CartesianGridView, f, cL, cR) where {O} =
  lineReach(Val(O ÷ 2 - 1), grid, f, cL, cR)

# The most cells past L and R along face f's line, at most K, that the box holds
# and that hold a state of their own; none if L or R does not.
@inline function lineReach(::Val{K}, grid::CartesianGridView{D}, f, cL, cR) where {K,D}
  (hasRealState(grid, cL) && hasRealState(grid, cR)) || return 0
  d  = faceDirection(grid, f)
  s  = pick(grid.S_stride, d)
  iL = pick(ijkOfIndex(grid.S_N, cL), d)
  n  = pick(grid.S_N, d)
  reach = 0
  for k = 1 : K
    (iL - k >= 1 && iL + 1 + k <= n) || break
    (hasRealState(grid, cL - k * s) && hasRealState(grid, cR + k * s)) || break
    reach = k
  end
  return reach
end

# The wide part of a central face gradient of column 'col' of A at face f of the
# box, beyond the two-point '(u_R - u_L)/h', at the widest order its stencil fits.
@inline function centralFaceCorrection(fg::CentralFace, grid::CartesianGridView, f, A, col)
  T  = eltype(A)
  cL, cR = LCell(grid, f), RCell(grid, f)
  reach  = centralReach(fg, grid, f, cL, cR)
  reach == 0 && return zero(T)
  d  = faceDirection(grid, f)
  s  = pick(grid.S_stride, d)
  h  = convert(T, pick(grid.C_dx, d))
  d0 = A[cR, col] - A[cL, col]
  d1 = A[cR + s, col] - A[cL - s, col]
  reach == 1 && return (convert(T, 3 / 12) * d0 - convert(T, 1 / 12) * d1) / h
  d2 = A[cR + 2s, col] - A[cL - 2s, col]
  return (convert(T, 13 / 36) * d0 - convert(T, 5 / 36) * d1 + convert(T, 1 / 90) * d2) / h
end

# The same as the cells and weights it sums, for an assembled row.
function centralFaceWeights(fg::CentralFace, grid::CartesianGridView, f)
  cL, cR = LCell(grid, f), RCell(grid, f)
  reach  = centralReach(fg, grid, f, cL, cR)
  reach == 0 && return Tuple{Int,Float64}[]
  d = faceDirection(grid, f)
  s = pick(grid.S_stride, d)
  h = pick(grid.C_dx, d)
  b = reach == 1 ? (3 / 12, -1 / 12) : (13 / 36, -5 / 36, 1 / 90)
  return [p for j = 0:reach for p in ((cR + j * s, b[j + 1] / h), (cL - j * s, -b[j + 1] / h))]
end

# The central cell gradient on the box.
function grad!(Gout, ::CentralDifference{O}, hostGrid::CartesianGrid{D}, U::AbstractVector{T},
               exec::ExecutionBackend = SerialExec();
               cells=notGhostMask(hostGrid, exec), neighbours=nothing,
               faces=nothing) where {O,D,T}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1:hostGrid.nCells) do c
    cells[c] || return
    g, _, _ = gradientAtCell(CentralDifference{O}(), grid, U, c, neighbours, faces, Val(D))
    for d = 1:D
      Gout[c, d] = g[d]
    end
  end
  return Gout, SolverFailure()
end

@inline function gradientAtCell(::CentralDifference{O}, grid, U::AbstractVector{T}, c, neighbours,
                                faces, ::Val{D}) where {O,T,D}
  ijk = ijkOfIndex(grid.S_N, c)
  # Inlined, so each direction is a constant and the mesh's tuples are read at it.
  g   = SmallVec((@inline d -> centralDerivative(Val(O), grid, U, c, ijk, d, neighbours)), Val(D))
  return g, zero(T), true
end

# The derivative along axis d at cell c, at the widest order up to O that the
# cells on both sides allow, one-sided where only one side has a neighbour.
@inline function centralDerivative(::Val{O}, grid, U::AbstractVector{T}, c, ijk, d,
                                   neighbours) where {O,T}
  s = pick(grid.S_stride, d)
  i = pick(ijk, d)
  n = pick(grid.S_N, d)
  h = convert(T, pick(grid.C_dx, d))
  up = 0
  for k = 1 : O ÷ 2
    (i + k <= n && usableNeighbour(neighbours, c + k * s)) || break
    up = k
  end
  down = 0
  for k = 1 : O ÷ 2
    (i - k >= 1 && usableNeighbour(neighbours, c - k * s)) || break
    down = k
  end
  m = min(up, down)
  return m >= 4 ? (convert(T, 672) * (U[c + s] - U[c - s]) - convert(T, 168) * (U[c + 2s] - U[c - 2s]) +
                   convert(T, 32) * (U[c + 3s] - U[c - 3s]) - convert(T, 3) * (U[c + 4s] - U[c - 4s])) /
                  (840 * h) :
         m >= 3 ? (convert(T, 45) * (U[c + s] - U[c - s]) - convert(T, 9) * (U[c + 2s] - U[c - 2s]) +
                   (U[c + 3s] - U[c - 3s])) / (60 * h) :
         m == 2 ? (convert(T, 8) * (U[c + s] - U[c - s]) - (U[c + 2s] - U[c - 2s])) / (12 * h) :
         m == 1 ? (U[c + s] - U[c - s]) / (2 * h) :
         up >= 1 ? (U[c + s] - U[c]) / h :
         down >= 1 ? (U[c] - U[c - s]) / h : zero(T)
end


# Check that the halo covers the gradient stencil. A truncated stencil can
# create a seam without raising an error or producing NaN.
function checkGradientHalo(grid, problem, scheme)
  part = grid.partition
  isempty(part.neighbour) && return          # undecomposed: no halo
  need = gradientHaloDepth(problem, scheme)
  need <= part.haloDepth && return
  error("This scheme computes a gradient reaching ", need, " closure steps ",
        "but the grid was built with haloDepth = ", part.haloDepth, ". The ",
        "cells whose gradient is read would have a truncated stencil and the ",
        "solution would develop a seam. Rebuild the grid with haloDepth = ",
        need, ", which is what Oblique.haloDepth(problem, scheme) returns.")
end

# Halo depth required by a problem's gradient under a scheme, or zero when none
# is built. There is no default because an undeclared requirement cannot be
# checked.
gradientHaloDepth(problem, scheme) =
  error("gradientHaloDepth is not defined for ", typeof(problem), " under ",
        typeof(scheme), ".")
