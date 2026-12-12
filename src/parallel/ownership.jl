# Who owns a cell: this rank, another rank, or a boundary condition.

# Cell types:
#   INTERIOR  owned by this rank and included in advancement and output
#   HALO      owned by another rank and read locally
#   GHOST     boundary-condition storage or a blocked cell
@enum CellType INTERIOR HALO GHOST

# Keep the first argument untyped so the same field read serves GridView.
"""
    isOwned(grid, c)

Whether cell `c` belongs to this rank's part of the domain: neither a ghost
beyond a boundary nor a halo copy of another rank's cell. Totals and output
run over the owned cells.
"""
@inline isOwned(grid, c)    = grid.cellType[c] === INTERIOR

"""
    isNotGhost(grid, c)

Whether cell `c` holds a state the scheme computes, owned or a halo copy,
rather than a ghost a boundary condition fills.
"""
@inline isNotGhost(grid, c) = grid.cellType[c] !== GHOST
@inline isGhost(grid, c)    = grid.cellType[c] === GHOST
