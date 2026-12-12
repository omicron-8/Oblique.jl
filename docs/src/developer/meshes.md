# Meshes

```@meta
CurrentModule = Oblique
```

## The domain and its mesh

**A grid is a `Domain{D,M}`**: a mesh `M` and the host's administration of it,
the boundary groups' names and conditions, the partition, an embedded body's
recipe and a device copy. `CartesianGrid{D}`, `UnstructGrid{D}`, `OctreeGrid{D}`
and `FaceBasedGrid{D}` are aliases of `Domain` over the mesh types, so every
signature reads as a grid's. A regrid replaces `grid.mesh` and keeps the domain,
which is the object drivers and caches hold.

**A mesh is immutable and is its own view.** Its containers are type
parameters, so the same mesh over device storage is `isbits` with no method
rewritten; `CartesianMeshH` and the like are the host spellings. A mesh is built
whole: a domain refuses the assignment of a mesh field. A builder computes the
masks it derives from accessors on a provisional mesh, since an accessor reads
every field the mesh carries, and then builds the mesh with them. A cache that
depends on the mesh compares its identity, which is enough because a change is
always a new mesh.

**Each device accessor is implemented once, on the mesh, and the domain forwards
it**: `domain.jl` generates `f(grid::Domain, a) = f(grid.mesh, a)` of
fixed arity, so it never overlaps a mesh method. The device set is the geometry
(`cellVolume`, `cellCentroid`, `faceArea`, `faceNormal`, `faceDistance`,
`cellSecondMoment`, ...), the connectivity (`LCell`, `RCell`, `nCellFaces`,
`cellFace`, `cellFaceGeom`, `stencil`), and the classification (`isOwned`,
`isNotGhost`, `cellNeedsGradient`, `periodicImage`, `hasRealState`,
`isCutCell`). The host set is the boundary groups, a `Dict`, the partition,
the body, the identifiers `domainCellId`, `mortonId` and `globalCellId`,
`cellsAdjacent`, and the plural `cellCentroids` and `cellVertexes`. A fallback is
written on `Mesh`, as `periodicImage(grid::Mesh, c) = 0`.

**The hot path hoists the view**: a routine whose first argument is `hostGrid`
binds `grid = gridView(hostGrid, exec)` above its loop and leaves the body
unchanged. For a host backend the view is the mesh; for a device, its copy.
Worth about 20% of a solve on every mesh: the immutable view stays in
registers. Capturing the whole mesh rather than a smaller view costs about 3%
in the reconstruction and the face flux.

## Cells, faces and groups

`cellType` is `INTERIOR` (owned and advanced), `HALO` (another rank's cell, read
but not advanced, reduced or written) or `GHOST` (a condition's slot). One field
rather than two booleans, which would allow "owned and ghost". The ownership
predicates take an untyped first argument and read the field directly, so they
serve a mesh and a grid alike.

**Boundary groups are named**, and a group's faces are the mesh's, held flat in
`mesh.patches`: per face the interior and ghost cells, the face, the normal's
direction and the boundary-normal spacing `dx`. The domain holds the names, each
group's range of those arrays, one condition per group in a
`Vector{BoundaryCondition}` behind a function barrier, and a revision.
`grid.boundaryGroup[:x]` is a handle whose fields are views of the mesh's arrays,
so one held across a regrid reads the new mesh. **The order of the groups is
observable**: it decides the last writer of a shared ghost and the summation
order of an implicit assembly, so groups keep the order they were added and the
handle `Dict` is rebuilt by inserting them in it. A loop visits one face per
ghost (`ghostRep`), since blocked and cut meshes have faces sharing a ghost and
the serial answer is the last write.

**Attaching a condition bumps the revision**, which an implicit operator's cache
checks: re-attaching a condition changes neither the grid, the step nor the
problem, yet changes the ghost rows' constants. The revision sees a condition
set, not a field mutated, which is why conditions are immutable values. The one
exception is a condition holding an array of each face's values, which a
callback writes between steps: it says so, `variesInTime`, and PISO takes its
rows' constants again each step rather than from the assembly.

**A condition is stated once and used three ways**: `ghostRelation`, the ghost as
a weighted sum of cells plus a constant, a `GhostRelation{N}` whose arity is a
type parameter so it is `isbits`, gives the explicit ghost (`fillByRelation!`),
the sparse matrix row (`assembleBoundaryEquation!`) and the matrix-free row
(`collectGhostRows!`, a `GhostRowList` CSR), all from one statement. A ghost row
belongs to the rank owning its interior cell, so a decomposed row set
partitions the serial one; a covered cell's value arrives by exchange and is not
a row (`ghostArrivesByExchange`), which only a Krylov solver, measuring its own
residual, noticed.

**A stencil kind is a type**, `FaceNeighbours`, `CornerNeighbours`,
`WideNeighbours`, so `stencilSize` returns a `Val` by dispatch and each mesh has
one non-allocating `stencil` method. Each kind declares `stencilReach`, the
closure steps it spans in the mesh's adjacency, with no default: an undeclared
reach cannot produce a safe halo.

**`cellNeedsGradient`** marks where gradients are read: owned cells and their
face neighbours. A gradient is never exchanged, so it must be
computable locally where read: such a cell is a closure step from ownership and
its stencil reaches `gradientReach` further, so the halo is
`1 + gradientReach`, which `checkGradientHalo` enforces.

**`valueLocation`** is where a cell's value lives, the centroid or a cut cell's
fluid centroid, and `cellCentroid` the mesh's geometry, which output and the
regrid read; gradients and reconstructions measure from the first.

## The box

One ghost layer per side is interleaved with the interior in one linear index:
interior cell `j` is at index `j + ng`. Faces are numbered in blocks by normal
direction, `x` first, IJK-ordered within each, `S_faceSplit` marking the blocks;
no face between two ghosts is stored. A cell's `i`-th face is the low side in
direction `(i+1)÷2` for odd `i`, the high side for even; the lower-IJK cell is
always `L`. The per-dimension fields are `SmallVec`s and the stencil tables an
`NTuple{3,Matrix}`, so lengths fold and a device adapts them elementwise.

**Index-range comparisons are tautological on every grid** and cannot identify a
boundary cell: on a blocked box an interior cell can be a ghost. What touches a
physical boundary is derived from the groups (`cellHasBoundary`), periodic
pairings excluded, which would otherwise drop the limiters to first order
along them.

**Geometry is evaluated at the global index** (`S_ijkOffset`, `S_globalN`), since
`(x1Loc - x0Loc)/nLoc` does not reproduce `(x1 - x0)/N` to the last bit; so a
decomposed piece is the serial box's geometry bit for bit.

**Each axis is a strategy**, the mesh's last type parameter, a tuple:
`UniformAxis()`, which holds nothing, or `GradedAxis`, its faces and widths at
every global index the piece reaches. A box whose axes are all uniform,
`UniformBox`, keeps its own accessor methods, more specific than the general
ones, so the uniform box runs the code it always ran. The general methods map
over the axes, a uniform axis of a graded box taking the uniform arithmetic term
for term, and select an axis at a run-time index by peeling the tuple
(`atAxis`). Widths past an end are copies, the mirror past a wall and the cells
across a periodic side, so a seam's two faces have one distance bit for bit. A
graded axis's `C_dx` is NaN, so anything that still reads it shows.

## The unstructured grid

Cells are `[owned | halo | ghost]`, faces `[internal | boundary]`, a boundary
face's ghost its `L` cell. **One builder makes every unstructured mesh**, from
points, faces as point lists, owners and neighbours and patches; the 2D
quadrilateral importer, the duct, the block mesh and OpenFOAM's reader are front
ends listing those. A 3D face's and cell's geometry is OpenFOAM's arithmetic step
for step, so an imported mesh's volumes and centres are OpenFOAM's bit for bit.
A ghost is the cell's mirror across its face, so across a boundary face the
distance is twice the centroid's distance along the normal, which the
conditions' `dx` is too: the full distance stretched a wall's gradient on a cell
the face is skewed to. Stencils come from the connectivity. A periodic pair is
carried by the halo: the cells across are halo copies, moved by the translation,
filled by the exchange even on one rank, and the paired groups are empty.

**A cell order renumbers the built mesh** (`cellOrder`, `cellOrdering.jl`). The
builder makes the mesh in the order it is given, its geometry and stencils
included, then moves each cell's and face's rows to their new places and
renames the cells and faces every list holds, each list's entries kept in
their order. A cell's faces and stencil are then summed in the given order, so
an explicit run, or a fixed number of Jacobi sweeps, equals the given order's
bit for bit, matched by `domainCellId`, which keeps the given number. The
internal faces are sorted by their cells' smaller and then larger new number.
The boundary faces, their ghosts and the points keep their places, so a group's
faces stay in their order. A decomposed run cuts the renumbered whole, whose
pieces keep its order. Building from lists renumbered first would instead sum
a polyhedron's pyramids, and a cell's faces, in another order, and move every
result in its last bit.

**A block mesh** makes each corner's, edge's and block face's points once, so
blocks sharing corners share points with no merge; a block's interior is the
transfinite interpolation of its edges; faces are found by each cell side's
sorted points; and cells, internal faces and patches are numbered as `blockMesh`
numbers them.

## The octree

A cell is `(cellIJK, cellLevel)`, so every geometric accessor is arithmetic; a
cell's size is the root's times `2^-level` from the exponent's bits (`levelScale`),
exact. Stored are the connectivity and each face's axis and owner. The leaves are
in Morton order; `domainCellId` packs `(code, level)` into one `Int64`, an
identity, and `mortonId` is the order. **`buildOctree` is the one builder**, used
by the constructor, a rank's piece, the repartition, a restart and an embedded
body, in stages: leaves and owners; connectivity and halo lists; with a body,
its halo layers, classification, cut geometry, covered cells, wall faces and
their ghosts and groups, stencils and redistribution's neighbourhoods; then the
mesh, once. **The faces an owned cell reads are numbered first**
(`nComputedFaces`), each block in generation order, and every face loop stops
there; a step saves 0.4 to 0.5 times the share of faces skipped.

A face is generated once, by its finer cell, the low side breaking a tie, and its
`L` is the lower-coordinate cell, so every normal is `+e_d` and the face frame a
component swap. A coarse cell beside finer ones has a face for each,
so `nCellFaces` is never assumed constant. 2:1 balance is enforced
across faces only, to a fixed point. A neighbour region inside the root box but
covered by no local leaf is a seam: legal for a halo cell, an internal error for
an owned one. `checkOctreeInvariants` is a collective, counting covered leaves,
which are ghosts but still leaves of the tree.

**A periodic tree is the one-rank piece of itself**: the cells across a periodic
side are copies of leaves moved by a root box, stored after the root box's
leaves so the Morton order of the rest is untouched.

## Cut cells in the mesh

`embedBoundary!` records the body as the domain's recipe and rebuilds the mesh
with it. Afterwards four accessors answer differently, the volume the fluid's,
the area the aperture, the wall face's normal and centroid the level set's, and
nothing else in the solver changes, since the gather was already
`(1/V_c) sum_f (+-) A_f F_f`. A covered cell is `GHOST`, out of every
stencil but still a leaf; its `cutIndex` is `-1` owned or `-2` halo, so a
decomposed tree counts it once. The wall is a real face, the last of its block,
`faceAxis == WALL_FACE`, with its own ghost and the fluid on `L`; faces buried in
the solid join its group with zero aperture, so a driver that left the state
zero inside the body gets no NaN. Decomposed, a halo cell's cut volume, wall area
vector and distance, sums over a face list it lacks, come from its owner in one
exchange at setup, and `kappa`, an integer, is exchanged so the halo need only be
twice a neighbourhood's reach. `embedBoundary!` is a collective.
