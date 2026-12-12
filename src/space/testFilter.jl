# The test filter of a dynamic subgrid model: a cell's value averaged with its
# face neighbours', and how the procedure's two contractions are averaged.

abstract type TestFilter end

"""
    FaceFilter(; ratio = nothing)

The test filter of a dynamic subgrid model: a cell's filtered value is the
area-weighted mean of its faces' values, each face's the linear interpolation
between its two cells, as OpenFOAM's `simpleFilter` takes it. It reads the
cells that hold a state of their own, as the cell gradients do: at a
condition's face the cell's own value stands for the ghost's. It is exact for
a uniform field everywhere and for a linear one on the box, graded or not,
away from a condition.

`ratio` is its width over the mesh's filter width. `nothing`, the default,
measures it in each cell from the filter's own weights, its variance per
direction added to the mesh filter's: on a box of cubes `sqrt(1 + 6/D)`, 2 in
2D and `sqrt(3)` in 3D. A number states it, as OpenFOAM's 2.
"""
struct FaceFilter{R} <: TestFilter
  ratio :: R
end

function FaceFilter(; ratio::Union{Nothing,Real} = nothing)
  ratio === nothing || ratio > 1 ||
    error("FaceFilter: the ratio of the test filter's width to the mesh's must exceed one.")
  return FaceFilter(ratio === nothing ? nothing : float(ratio))
end

withFloatType(::Type{T}, f::FaceFilter{Nothing}) where {T} = f
withFloatType(::Type{T}, f::FaceFilter{<:Real}) where {T} = FaceFilter{T}(f.ratio)

# What the filter reads of each computed face, once an evaluation, in the
# state's float type: the weight of L's value in the linear interpolation to
# the face, and the offset from L's value location to R's, '(face, 1 + D)'. A
# condition's face is never sampled and holds a half and no offset.
function filterFaces!(::FaceFilter, hostGrid::Grid{D}, ws, exec) where {D}
  grid = gridView(hostGrid, exec)
  Wf   = alloc!(ws, nComputedFaces(hostGrid), 1 + D)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    T      = typeof(zero(Wf[f, 1]))
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cL) || conditionGhost(grid, cR)
      Wf[f, 1] = one(T) / 2
      for d = 1 : D
        Wf[f, 1 + d] = zero(T)
      end
    else
      Wf[f, 1] = convert(T, interpolationWeight(grid, f, cL, cR))
      r = valueLocation(grid, cR) - valueLocation(grid, cL)
      for d = 1 : D
        Wf[f, 1 + d] = convert(T, r[d])
      end
    end
  end
  return Wf
end

# One face of cell c as the filter samples it, from the faces' array 'Wf': the
# cell across it, where the sample sits; the cell whose state and gradient
# stand for that one ('gradientCell', a periodic ghost's image), or 0 at a
# condition's face, where the cell's own value stands; that cell's share of the
# linear interpolation to the face times the face's area; the area; and the
# sample's offset from the cell.
@inline function faceFilterSample(grid::GridOrView{D}, Wf::AbstractMatrix{T}, c, i) where {D,T}
  f, _ = cellFace(grid, c, i)
  cL   = LCell(grid, f)
  n    = cL == c ? RCell(grid, f) : cL
  a    = convert(T, faceArea(grid, f))
  g    = gradientCell(grid, n)
  r    = cL == c ? SmallVec(d -> Wf[f, 1 + d], Val(D)) : SmallVec(d -> -Wf[f, 1 + d], Val(D))
  g > 0 || return n, g, zero(T), a, r
  w = Wf[f, 1]
  return n, g, a * (cL == c ? 1 - w : w), a, r
end

# The test filter of columns 1 and 2 of a cell field W at owned cell c, a
# correction about the cell's values, so a uniform field passes exactly.
@inline function filteredPair(::FaceFilter, grid, Wf, W, c)
  T    = eltype(W)
  w1   = W[c, 1]
  w2   = W[c, 2]
  sum1 = zero(T)
  sum2 = zero(T)
  area = zero(T)
  for i = 1 : nCellFaces(grid, c)
    _, g, s, a, _ = faceFilterSample(grid, Wf, c, i)
    area += a
    s > 0 || continue
    sum1 += s * (W[g, 1] - w1)
    sum2 += s * (W[g, 2] - w2)
  end
  return w1 + sum1 / area, w2 + sum2 / area
end

# The test filter of the first column of W in every owned cell, zero elsewhere,
# and of its second with it.
function testFilter!(out, tf::TestFilter, hostGrid::Grid, W, ws, exec)
  m     = mark!(ws)
  Wf    = filterFaces!(tf, hostGrid, ws, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    out[c, 1] = zero(eltype(out))
    out[c, 2] = zero(eltype(out))
    owned[c] || return
    f1, f2    = filteredPair(tf, grid, Wf, W, c)
    out[c, 1] = f1
    out[c, 2] = f2
  end
  release!(ws, m)
  return out
end

# The square of the test filter's width over the mesh filter's 'delta' in cell
# c: stated, or measured from the filter's weights. 'area' is the sum of the
# cell's faces' areas, 'offset' and 'spread' the weighted sums of each sample's
# offset from the cell and of its square. The filter's variance per direction,
# 'spread / area - |offset / area|^2' over the dimension, adds to the mesh
# filter's, 'delta^2 / 12', a top hat's.
@inline testRatioSquared(tf::FaceFilter{<:Real}, area, offset, spread, delta, D) = tf.ratio * tf.ratio

@inline function testRatioSquared(::FaceFilter{Nothing}, area, offset, spread, delta, D)
  m = offset / area
  return 1 + 12 * (spread / area - dot(m, m)) / (D * delta * delta)
end

# How the procedure's numerator and denominator are averaged before their ratio.
abstract type CoefficientAverage end

"""
    FilterAverage()

The dynamic coefficient's numerator and denominator each passed through the
test filter once more before their ratio: an average over a cell and its face
neighbours, which a mesh with no homogeneous direction allows. The default.
"""
struct FilterAverage <: CoefficientAverage end

"""
    NoAverage()

The dynamic coefficient of each cell from its own numerator and denominator,
Germano's procedure with no average, which changes sign from cell to cell; to
compare with `FilterAverage()`.
"""
struct NoAverage <: CoefficientAverage end

"""
    LagrangianAverage(; theta = 1.5)

The dynamic coefficient's numerator and denominator each averaged along the
flow's pathlines [Meneveau1996](@cite), two scalars of the state of the
model's own, `I_LM` and `I_MM`, carried by the flow and relaxed toward each
cell's contractions `L:M` and `M:M` over the time
`T = theta Delta (I_LM I_MM)^(-1/8)`, with `C = I_LM / I_MM`. `I_LM` is held
at zero or more, so the coefficient is too, and `I_MM` is taken no smaller than
`1e-8 (Delta^2 |S|^2)^2`, so a cell whose averages are far below its strain's
scale, as where a strain reaches averages of zero, takes almost none. The averages need no homogeneous
direction, and their memory is the flow's: a coefficient that changes sign
from cell to cell is averaged over the eddies that carry it.
"""
struct LagrangianAverage <: CoefficientAverage
  theta :: Float64
end

function LagrangianAverage(; theta::Real = 1.5)
  theta > 0 || error("LagrangianAverage: the time scale's factor theta must be positive.")
  return LagrangianAverage(Float64(theta))
end
