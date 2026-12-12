# Embedded geometry on a mesh: cell classification, staircase boundaries,
# image-point stencils and ghost-cell walls. Cut-cell volumes and apertures are
# implemented separately in cutCells.jl.

# CellType describes storage ownership; CellClass describes how geometry
# intersects a cell. Consumers decide how to handle CUT cells.
@enum CellClass UNCOVERED CUT COVERED

# Distance from a cell centre to its farthest vertex, using the generic grid interface.
@inline function cellCircumradius(grid::Grid{D}, cell::Int) where {D}
  c  = cellCentroid(grid, cell)
  r2 = 0.0
  for i = 1 : nCellVerts(grid, cell)
    d  = cellVertex(grid, cell, i) - c
    r2 = max(r2, dot(d, d))
  end
  return sqrt(r2)
end

# Classify one cell against the body. The Lipschitz bound proves cells outside
# a narrow surface band uncovered or covered; only cells in the band need
# vertex and centre sampling.
#
# A feature smaller than a cell may fall between samples and be missed. The
# mesh must resolve the body.
function classifyCell(grid::Grid{D}, cell::Int, geom::ImplicitGeometry{D},
                      t = 0.0) where {D}
  c    = cellCentroid(grid, cell)
  phiC = signedDistance(geom, c, t)
  R    = lipschitzConstant(geom) * cellCircumradius(grid, cell)

  phiC >   R && return UNCOVERED
  phiC <= -R && return COVERED

  # Count strict signs separately. A zero lies on the closed solid boundary but
  # touching a cell at a vertex does not make the cell cut.
  nNeg = phiC < 0 ? 1 : 0
  nPos = phiC > 0 ? 1 : 0
  for i = 1 : nCellVerts(grid, cell)
    phi = signedDistance(geom, cellVertex(grid, cell, i), t)
    phi < 0 && (nNeg += 1)
    phi > 0 && (nPos += 1)
  end

  nNeg == 0 && return UNCOVERED     # nothing strictly inside: it only touches
  nPos == 0 && return COVERED       # nothing strictly outside
  return CUT
end

# Mesh snapping is determined by floating-point coordinates. The marker path
# uses cell centres and is insensitive to face-coordinate roundoff.

# Classify every cell, including ghost rows; callers decide which classes matter.
function classifyCells(grid::Grid{D}, geom::ImplicitGeometry{D}, t = 0.0) where {D}
  out = Vector{CellClass}(undef, grid.nCells)
  for c = 1 : grid.nCells
    out[c] = classifyCell(grid, c, geom, t)
  end
  return out
end

# Count each cell class for geometry-resolution diagnostics.
function classCounts(grid::Grid{D}, geom::ImplicitGeometry{D}, t = 0.0) where {D}
  nU = nC = nS = 0
  for c = 1 : grid.nCells
    k = classifyCell(grid, c, geom, t)
    k === UNCOVERED ? (nU += 1) : k === CUT ? (nC += 1) : (nS += 1)
  end
  return (uncovered = nU, cut = nC, covered = nS)
end


# Name surfaces with one Symbol or a tag-indexed collection. Validate all tags
# before building boundary groups.
function surfaceNameTable(geom::ImplicitGeometry, names)
  used  = tagsUsed(geom)
  table = Dict{Int8,Symbol}()

  for tg in used
    if names isa Symbol
      table[tg] = names
    elseif names isa AbstractDict
      haskey(names, tg) || haskey(names, Int(tg)) ||
        error("the geometry can emit surface tag ", tg, " and 'names' has no ",
              "entry for it. Tags in use: ", used, ".")
      table[tg] = haskey(names, tg) ? names[tg] : names[Int(tg)]
    else
      1 <= tg <= length(names) ||
        error("the geometry can emit surface tag ", tg, " and 'names' has only ",
              length(names), " entries. Tags in use: ", used, ".")
      table[tg] = names[tg]
    end
  end

  for (tg, nm) in table
    nm === :none &&
      error("surface tag ", tg, " is named :none, which is reserved for a cell ",
            "that stays ACTIVE. Give the surface a name of its own.")
  end
  return table
end


# Build staircase markers for CartesianGridBlocked. Block cells whose centres
# lie in the solid so a face-aligned body keeps its intended size. This path is 2D.
function markersFromGeometry(grid::CartesianGrid{D}, geom::ImplicitGeometry{D};
                             names = :body, t = 0.0) where {D}
  table = surfaceNameTable(geom, names)
  Nint  = Tuple(gridShape(grid) .- 2 * grid.S_nGhost)
  markers = fill(:none, Nint)

  for I in CartesianIndices(markers)
    ijk = SmallVec(d -> I[d] + grid.S_nGhost, Val(D))
    x   = cellCentroid(grid, indexOfIJK(gridShape(grid), ijk))
    if signedDistance(geom, x, t) <= 0
      markers[I] = table[surfaceTag(geom, x, t)]
    end
  end
  return markers
end

# Build the grid once and classify markers against that same grid. Return the
# grid and integer markers.
function CartesianGridBlocked(N, x0, x1, geom::ImplicitGeometry{2};
                              names = :body, t = 0.0)
  box = CartesianGrid(N, x0, x1)
  return _blockedGrid(gridView(box), markersFromGeometry(box, geom; names = names, t = t))
end
