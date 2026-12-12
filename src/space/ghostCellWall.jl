# Image points and interpolation stencils for a ghost-cell wall. Reflect a
# covered-cell centre through the nearest surface point:
#
#     x_BI = x_G - phi*n        the body intercept, the nearest surface point
#     x_IP = x_G - 2*phi*n      the image point, x_G mirrored through it
#
# For phi < 0, both points move outward along n. An exact signed-distance
# normal is constant along this segment, so no iteration is required.

# CSR-like image-point stencil with a separate Float64 weight array.
struct WallStencil{D}
  gcell    :: Vector{Int64}      # the covered cell being filled
  normal   :: Matrix{Float64}    # (nG, D) unit, pointing OUT of the solid
  wallDist :: Vector{Float64}    # |phi| at the ghost centroid; a wall distance
  tag      :: Vector{Int8}       # which named surface is nearest
  offset   :: Vector{Int64}      # (nG+1) into cell/weight
  cell     :: Vector{Int64}      # fluid cells the image point reads
  weight   :: Vector{Float64}    # sum to 1, and exact for a linear field

  nLinear   :: Int64             # ghost cells that got a linear-exact fit
  nFallback :: Int64             # ... and that fell back to inverse distance
  nSubmerged:: Int64             # ... whose image point was not in the fluid
end

Base.length(s::WallStencil) = length(s.gcell)

# Fluid cells within 'layers' wide-neighbour steps of the seed.
function _fluidNeighbourhood(grid::Grid, seed::Int, layers::Int)
  out      = Int64[]
  seen     = Set{Int64}((seed,))
  frontier = Int64[seed]

  for _ = 1 : layers
    nextFrontier = Int64[]
    for c in frontier
      for nb in stencil(grid, c, WideNeighbours())
        (1 <= nb <= grid.nCells) || continue        # a corner can step outside
        nb in seen && continue
        push!(seen, nb)
        push!(nextFrontier, nb)
        isNotGhost(grid, nb) && push!(out, nb)      # a covered cell is not fluid
      end
    end
    frontier = nextFrontier
  end
  return out
end

# Moving-least-squares weights at xIP. The constraints reproduce linear fields
# exactly. Scale offsets by h for conditioning; Cholesky is both the solve and
# the degeneracy test.
function _mlsWeights(grid::Grid{D}, cells::Vector{Int64}, xIP, h::Float64) where {D}
  n = length(cells)
  w = Vector{Float64}(undef, n)
  n == 0 && return (w, false)

  m  = D + 1
  A  = zeros(m, m)
  P  = Vector{Float64}(undef, m)
  Ps = Vector{Vector{Float64}}(undef, n)
  ws = Vector{Float64}(undef, n)

  for i = 1 : n
    d = (cellCentroid(grid, cells[i]) - xIP) / h
    P[1] = 1.0
    for k = 1:D; P[k+1] = d[k]; end
    # Weight the fit by inverse distance so nearby cells dominate smoothly.
    wi    = 1.0 / (dot(d, d) + 1.0e-6)
    ws[i] = wi
    Ps[i] = copy(P)
    for a = 1:m, b = 1:m
      A[a,b] += wi * P[a] * P[b]
    end
  end

  if n >= m
    F = cholesky(Symmetric(A), check = false)
    if issuccess(F)
      e1    = zeros(m); e1[1] = 1.0
      z     = F \ e1
      for i = 1 : n
        w[i] = ws[i] * dot(Ps[i], z)
      end
      return (w, true)
    end
  end

  # Fall back to inverse-distance weights for a degenerate stencil. This still
  # reproduces constants exactly.
  s = sum(ws)
  for i = 1 : n; w[i] = ws[i] / s; end
  return (w, false)
end

# Build image-point stencils for covered cells that border fluid.
function wallStencil(grid::Grid{D}, geom::ImplicitGeometry{D},
                     gcells::AbstractVector{<:Integer};
                     t = 0.0, layers::Int = 2) where {D}
  nG     = length(gcells)
  gcell  = Vector{Int64}(undef, nG)
  normal = zeros(nG, D)
  wdist  = Vector{Float64}(undef, nG)
  tags   = Vector{Int8}(undef, nG)
  offset = Vector{Int64}(undef, nG + 1)
  cells  = Int64[]
  wts    = Float64[]
  offset[1] = 1

  nLinear = nFallback = nSubmerged = 0

  for k = 1 : nG
    g   = Int64(gcells[k])
    x   = cellCentroid(grid, g)
    p   = probe(geom, x, t)
    n   = p.normal
    xIP = x - 2.0 * p.distance * n          # p.distance < 0, so this moves out

    gcell[k] = g
    wdist[k] = -p.distance
    tags[k]  = p.tag
    for d = 1:D; normal[k,d] = n[d]; end

    # Count image points outside the fluid; their reflection has no valid sample.
    signedDistance(geom, xIP, t) <= 0 && (nSubmerged += 1)

    nbrs = _fluidNeighbourhood(grid, g, layers)
    # Put the nearest cell first as the correction reference.
    sort!(nbrs, by = c -> begin d = cellCentroid(grid, c) - xIP; dot(d, d) end)

    h    = max(cellCircumradius(grid, g), eps())
    w, linear = _mlsWeights(grid, nbrs, xIP, h)
    linear ? (nLinear += 1) : (nFallback += 1)

    append!(cells, nbrs)
    append!(wts, w)
    offset[k+1] = offset[k] + length(nbrs)
  end

  return WallStencil{D}(gcell, normal, wdist, tags, offset, cells, wts,
                        nLinear, nFallback, nSubmerged)
end

# Interpolate one column to every image point. Use corrections to the nearest
# cell so a uniform field remains bit-identical.
function interpolateToImagePoints(s::WallStencil, A::AbstractVector)
  out = zeros(length(s))
  for k = 1 : length(s)
    lo, hi = s.offset[k], s.offset[k+1] - 1
    hi < lo && continue
    a0  = A[s.cell[lo]]
    acc = a0
    for p = lo : hi
      acc += s.weight[p] * (A[s.cell[p]] - a0)
    end
    out[k] = acc
  end
  return out
end


# Ghost-cell embedded wall.
# Read the solution at a covered cell's image point and reflect its normal
# momentum. This imposes an inviscid slip wall without changing mesh geometry.
# The condition sets ghost states directly; the ordinary flux then sees the
# level-set normal rather than an axis-aligned face normal.

"""
    GhostCellWall(group, grid, geom)

The ghost-cell wall of a blocked box: each blocked cell beside the fluid in the
boundary group `group` takes the flow's state at its mirror image through the
surface of `geom`, interpolated by moving least squares, with its wall-normal
momentum reversed. It imposes the surface's own normal through the ordinary
flux, so a flow along an inclined wall stays along it, but mass leaks through
the wall. It is built from the grid and attaches itself. It runs serial, static
and under `CellBoundary()`; a regrid and a device refuse it.
"""
mutable struct GhostCellWall{D} <: BoundaryCondition
  imagePoints :: WallStencil{D}
end

# GhostCellWall cannot survive a regrid because its stencil is mesh-specific.
survivesRegrid(::GhostCellWall) = false

# Still host control flow: the ghost loop would walk the solution one element at a
# time.
deviceRefusal(::GhostCellWall) =
  "It fills each covered cell from an interpolation stencil of host vectors, built " *
  "for one fixed mesh -- which is also why it does not survive a regrid. Cut cells " *
  "are the embedded-wall path that does run on a device; otherwise run this case on " *
  "a host backend."

# Build the condition from the grid and geometry at setup.
function GhostCellWall(group::BoundaryGroup, grid::Grid{D},
                       geom::ImplicitGeometry{D}; t = 0.0, layers::Int = 2) where {D}
  group.nf > 0 ||
    error("GhostCellWall: the boundary group is empty, so no covered cell ",
          "borders fluid. Check that the geometry actually blocks cells of ",
          "this grid -- classCounts(grid, geom) reports what it covers.")

  bd = GhostCellWall{D}(wallStencil(grid, geom, unique(group.gcell); t = t,
                                    layers = layers))
  setBoundaryCondition!(group, bd)
  return bd
end

# Fill covered cells from image points. Inputs are real cells, so writes are
# disjoint from reads and visit order does not matter.
function evaluateBoundary!(bd::GhostCellWall{D}, group::BoundaryGroup, U, V, time,
                           physics, grid, exec) where {D}
  s  = bd.imagePoints
  nv = size(U, 2)
  T  = eltype(U)                 # the stencil is Float64 and is taken in the state's type

  for k = 1 : length(s)
    g = s.gcell[k]
    n = SmallVec(d -> convert(T, s.normal[k,d]), Val(D))

    # Use a correction to the nearest fluid cell for bit-identical uniform states.
    lo, hi = s.offset[k], s.offset[k+1] - 1
    c0 = s.cell[lo]
    for j = 1 : nv
      U[g,j] = U[c0,j]
    end
    for p = lo : hi
      c = s.cell[p]
      w = convert(T, s.weight[p])
      for j = 1 : nv
        U[g,j] += w * (U[c,j] - U[c0,j])
      end
    end

    # Negate each vector's wall-normal component. Reflection preserves total energy.
    for ivec in vectorRanges(physics)
      un = zero(T)
      for d = 1 : D
        un += U[g, ivec[d]] * n[d]
      end
      for d = 1 : D
        U[g, ivec[d]] -= 2 * un * n[d]
      end
    end

    updatePrimitive!(physics, U, V, g)
  end
  return
end

"""
    wallStencilReport(wall::GhostCellWall)

A ghost-cell wall's stencils, as a named tuple: `cells`, the ghosts it fills;
`linear`, those interpolated exactly for a linear field; `fallback`, those whose
neighbourhood was degenerate and fell back to inverse distance; and
`submerged`, image points inside the solid, which mean the geometry is not
resolved there.
"""
function wallStencilReport(bd::GhostCellWall)
  s = bd.imagePoints
  return (cells = length(s), linear = s.nLinear, fallback = s.nFallback,
          submerged = s.nSubmerged,
          meanStencil = length(s) == 0 ? 0.0 : length(s.cell) / length(s))
end
