# State redistribution, which stabilises a small cut cell, and the halo it needs.

"""
    embeddedHaloDepth(problem, scheme)

The halo to build a decomposed grid with when a body will be embedded in it:
the scheme's own, but at least 2, since state redistribution's neighbourhoods
reach a layer beyond a cell and a rank must see twice as far.
`embedBoundary!` measures their reach and refuses a halo too shallow, naming
the depth to rebuild with.

```julia
grid = Oblique.partitionedOctreeGrid(tree, owner, rank;
                                 haloDepth = Oblique.embeddedHaloDepth(problem, scheme), comm)
Oblique.embedBoundary!(grid, geom; names = :body)
```
"""
embeddedHaloDepth(problem, scheme) = max(haloDepth(problem, scheme), 2)


#
# Apply it. A no-op for every grid with no embedded body, which keeps this
# out of the way of the CartesianGrid path entirely.
#
@inline redistribute!(grid::Grid, U, ws, exec::ExecutionBackend = SerialExec()) = nothing

function redistribute!(grid::OctreeGrid, U, ws, exec::ExecutionBackend = SerialExec())
  srd = gridView(grid, exec).cut.srd
  srd.active || return nothing

  # The one message the operator sends, per stage rather than per step. A
  # neighbourhood is a set of cells and crosses a seam like anything else, so
  # it averages over halo cells -- and 'advance!' has just updated owned
  # cells and stopped, leaving those halo values a stage stale. One
  # 'exchangeHalo!' fixes that. 'active' is why every rank reaches this line,
  # including one whose own piece has no small cell.
  #
  # Undecomposed it returns on its first branch.
  exchangeHalo!(grid, U, ws, exec)

  nN = length(srd.nbhdOwner)
  nN == 0 && return nothing

  nv = size(U, 2)
  mk = mark!(ws)
  Qhat = alloc!(ws, nN, nv)

  # Step 2: the neighbourhood averages, in correction form about the owner
  # cell. Write-disjoint per neighbourhood. The weights are the mesh's and
  # Float64, and are taken in the state's float type.
  forEachCell(exec, 1:nN) do i
    o  = srd.nbhdOwner[i]
    lo = srd.nbhd.offset[i]
    hi = srd.nbhd.offset[i+1] - 1
    W  = convert(eltype(U), srd.nbhdWsum[i])
    for k = 1 : nv
      acc = zero(eltype(U))
      for p = lo : hi
        acc += convert(eltype(U), srd.nbhdWeight[p]) * (U[srd.nbhd.value[p], k] - U[o,k])
      end
      Qhat[i,k] = U[o,k] + acc / W
    end
  end

  # Step 3: the gather, also in correction form. Every cell reads only Qhat --
  # which is finished -- and writes only itself. This is a write-disjoint
  # loop that threads with no race.
  # A mask, not the grid: a body may not capture a 'Dict'.
  owned = ownedMask(grid, exec)
  forEachCell(exec, 1:length(srd.touched)) do t
    j = srd.touched[t]
    owned[j] || return
    lo = srd.memberOf.offset[t]
    hi = srd.memberOf.offset[t+1] - 1
    for k = 1 : nv
      acc = zero(eltype(U))
      for p = lo : hi
        acc += Qhat[srd.memberOf.value[p], k] - U[j,k]
      end
      U[j,k] += acc / (hi - lo + 1)
    end
  end

  release!(ws, mk)
  return nothing
end

"""
    redistributionReport(grid::OctreeGrid)

This rank's state redistribution, as a named tuple: `merged`, the cut cells
that could not stand alone; `neighbourhoods` and `touched`, the neighbourhoods
and the cells they reach; `maxSize`, how far the worst had to reach;
`minMerged`, the smallest fraction rescued; `underfilled`, neighbourhoods that
gathered less than a cell's worth of fluid; and `layers`, how many steps of
adjacency the deepest grew, half the halo it needs. Like `cutReport`, it
reduces nothing across ranks.
"""
function redistributionReport(grid::OctreeGrid)
  srd = grid.cut.srd               # host-side reporting, not a kernel's view
  n   = length(srd.nbhdOwner)
  return (merged = srd.nMerged, neighbourhoods = n, touched = length(srd.touched),
          maxSize = srd.maxSize, minMerged = srd.minMerged,
          underfilled = srd.nUnderfilled, layers = srd.nLayers,
          meanSize = n == 0 ? 0.0 : length(srd.nbhd.value) / n)
end
