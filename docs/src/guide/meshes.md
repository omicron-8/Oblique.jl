# Meshes

```@meta
CurrentModule = Oblique
```

Three meshes serve every physics: the box, the unstructured grid and the
octree. Each is built by a builder below; it holds ghost cells beyond its
boundary, which the conditions fill, and its boundary faces in named groups.

| builder | grid |
|---|---|
| `CartesianGrid(N, x0, x1; periodic = nothing, grading = nothing)` | a box of `N[d]` cells along each axis, 1D to 3D |
| `CartesianGridBlocked(N, x0, x1, markers)` | a 2D box with cells blocked by a `Symbol` array; returns `(grid, markerIntegers)` |
| `CartesianGridBlocked(N, x0, x1, geom; names)` | the same, blocked by an implicit geometry |
| `pictureToGrid(file)` | the markers read from a PNG, after `using PNGFiles` |
| `UnstructGrid(x; area = nothing)` | a duct: a 1D mesh whose faces are the points `x`, with the cross-section `area(x)` |
| `UnstructGrid(vc)` | a 2D mesh of quadrilaterals from an `(nx+1, ny+1, 2)` array of vertices |
| `UnstructGrid(points, faces, owner, neighbour, patches; periodic = [], haloDepth = 2, area = nothing)` | any unstructured mesh, 1D to 3D, from its points and faces |
| `UnstructGrid(mesh::BlockMesh; haloDepth = 2, area = nothing)` | a mesh of blocks, in the manner of OpenFOAM's `blockMesh` |
| `readPolyMesh(dir; dim = nothing, haloDepth = 2)` | a mesh read from OpenFOAM's `constant/polyMesh` |
| `readFluentMesh(path; dim = nothing, haloDepth = 2)` | a mesh read from an ANSYS Fluent `.msh` or `.msh.gz` file (ASCII or binary) |
| `OctreeGrid(x0, x1; level, maxLevel = level, refine = nothing, periodic = nothing, haloDepth = 2)` | a quadtree or octree |

## Using a grid

A grid's boundary faces are in the groups `grid.boundaryGroup`, by name, and
[Boundary conditions](boundaries.md) attaches a condition to each. `grid.nCells` counts
the ghost cells too. A cell's geometry is read through accessors:
`cellCentroid(grid, c)`, `cellVolume(grid, c)`, `cellVertex(grid, c, i)` and
`nCellVerts(grid, c)`; a face's through `faceArea(grid, f)`,
`faceCentroid(grid, f)` and `faceNormal(grid, f)`. `isOwned(grid, c)` says
whether a cell belongs to the domain, as against a ghost or another rank's.

## The box

`CartesianGrid(N, x0, x1)` is a box from the corner `x0` to `x1`, its sides
the groups `:left` and `:right` along the first axis, `:bottom` and `:top`
along the second, `:front` and `:back` along the third. It is the cheapest
mesh a step, since its geometry is arithmetic, and the only one on which the
1D limiters along an axis, the WENO reconstructions, the finite-difference
space, the central face gradients and `Richtmyer` run.

**Periodic**: `periodic = (true, false)` pairs the two sides of each axis that
wraps. Such a box copies one layer of cells across each pair into its ghosts,
which costs nothing a step, but has two limits. A scheme that reads three cells
along a line, the WENOs and the finite-difference space above order 2, needs
more than one layer. And no condition fills the corner ghosts of a doubly
periodic box, so a multidimensional limiter or a gradient over the cells
holding a state is one-sided in its four corner cells. A box decomposed into
one rank reaches across its sides through a halo instead, as deep as the
scheme needs, corners included:

```julia
dec  = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 1, periodic = (true, true),
                                  haloDepth = Oblique.haloDepth(problem, scheme))
grid = Oblique.partitionedGrid(dec, 0)
```

**Graded**: `grading` divides an axis unevenly, one entry for each axis in a
tuple or one for all: a ratio of the last cell to the first, a list of sections
`(length, cells, ratio)` as `MeshBlock` takes, or a function mapping `[0, 1]`
onto itself, increasing, whose values at `i/N` place the faces. A ratio of 1
leaves an axis uniform.

```julia
grid = Oblique.CartesianGrid([100, 160], [0.0, 0.0], [1.0, 0.15]; grading = (8.0, 4.0))
grid = Oblique.CartesianGrid([64, 96, 64], [0.0, -1.0, 0.0], [6.0, 1.0, 3.0];
                         grading = (1, s -> (1 + tanh(2.5 * (2s - 1)) / tanh(2.5)) / 2, 1),
                         periodic = (true, false, true))
```

A graded box is the block mesh of the same grading, cell for cell to
round-off, and keeps its lines: the 1D limiters run along a graded axis from
each cell's spacing, and a uniform axis keeps the uniform box's arithmetic. It
decomposes (`CartesianDecomposition` takes the same `grading`), restarts and
writes its faces as the `.vtr`'s coordinates. What weighs cells as on even
spacing is refused on it by name: `WENOJS`, `WENOZ`, `TENO`, `WENOUpwind`,
`TENOSensor`, `CentralFace`, `CentralDifference` and `Richtmyer`.

**Blocked**: `CartesianGridBlocked(N, x0, x1, markers)` deactivates every cell
whose marker is not `:none` and makes each marker a boundary group, so an
irregular 2D domain is a box with cells taken out. The markers can come from a
picture: `pictureToGrid(file)`, after `using PNGFiles`, reads a PNG, its black
pixels the domain and each other colour a group, and returns `pic.N` and
`pic.markers2D`. Or from an implicit geometry, `CartesianGridBlocked(N, x0, x1,
geom; names)`, a cell blocked when its centroid is in the solid. The blocked
cells replace the box's sides as its boundary, so they must enclose the
domain: a cell left active on the box's edge is refused, and so is a picture
whose domain touches the image's edge.

## Unstructured meshes

`UnstructGrid(points, faces, owner, neighbour, patches)` builds any
unstructured mesh, 1D to 3D: a point per row of `points`, each face's points in
a `CSRList`, the internal faces first, the cell on each side of a face, and
`patches` as `name => faceRange` pairs, each a boundary group. A 3D face's
points run by the right-hand rule out of its owner. A 3D cell's geometry is
OpenFOAM's, so an imported mesh's volumes and centres are OpenFOAM's bit for
bit. Its `.vtu` cells are polyhedra in 3D and polygons beyond quadrilaterals
in 2D. `periodic = [(:a, :b) => t]` pairs two patches, `b`'s faces `a`'s moved by
`t`, and the grid then reaches across them through a halo `haloDepth` deep.

**OpenFOAM's meshes**: `readPolyMesh(dir)` reads a `constant/polyMesh` directory,
ASCII, binary or compressed. A mesh one cell thick between `empty` patches is
2D. Each patch is a group of its name, and a translational `cyclic` pair is
periodic. A case `decomposePar` cut is read rank by rank by
`readDecomposedPolyMesh`, in [Threads, ranks and devices](parallel.md).

**ANSYS Fluent meshes**: `readFluentMesh(path)` reads an ANSYS Fluent `.msh` or
`.msh.gz` file, ASCII or binary (single or double precision), 2D or 3D. Each
boundary face zone becomes a group of its name, and translational periodic
zones paired by section `18` (`2018`/`3018` in binary) become periodic halos.
Non-conformal interfaces, hanging-node parent faces, axisymmetric boundaries,
two-sided internal baffles and rotational periodic pairs are refused.

**A duct**: `UnstructGrid(x; area)` is a 1D mesh whose faces are the points
`x`, in increasing order, with ends `:left` and `:right`. `area(x)` is its
cross-section, a face's area and, integrated, a cell's volume; `nothing`, the
default, is a unit section, the plain 1D mesh. Compressible flow there solves
the quasi-one-dimensional equations, the duct's wall pushing on the gas, so a
gas at rest stays at rest in any section and mass and energy are conserved.
Diffusion runs there too, its wall adiabatic; a viscous flow and Burgers'
equation are refused in a duct with a section. A zero area is allowed at an
end, an axis. `nozzle_1D.jl` runs a nozzle from a reservoir against its exact
flow.

### Choosing a cell order

A mesher numbers its cells as it made them, which on a mesh of tetrahedra,
prisms or polyhedra can scatter the two cells of a face over the whole list:
on a rotating detonation's 743 696 cells read from Fluent, the two cells of
half the internal faces were more than 42 000 apart. A loop over the faces
then reads its states from all over memory. `cellOrder` renumbers the cells
and the internal faces once the mesh is built, in `UnstructGrid`,
`readPolyMesh`, `readFluentMesh` and the grid of a `BlockMesh`:

- `GivenOrder()`, the default, keeps the order of the lists or the file;
- `MortonOrder()` numbers the cells along a Morton curve through their
  centroids: on that mesh half the faces' two cells are then within 6 of each
  other;
- `ReverseCuthillMcKee()` numbers them by reverse Cuthill-McKee on their
  faces, which keeps every face's cells within a band, 3 871 apart at most on
  that mesh, the bandwidth of an operator on it.

On that mesh a step of 3D Euler under MUSCL-Hancock took 7.9 s serially in
the file's order, 2.6 s in Morton's and 2.7 s in reverse Cuthill-McKee's, and
at four threads 2.5 s, 0.73 s and 0.76 s (`test/orderbench.jl`). On a GH200
the device's step took 54.0 ms, 39.7 ms and 42.9 ms, and the Grace host's at
72 threads 129 ms, 57 ms and 62 ms: the device gains least, its memory
system hiding more of the scatter. A box of
hexahedra from blocks is numbered well as built, and its cells shuffled cost
1.6 to 1.8 times as much a step until either order put them back. In Morton's
order `blockPartition` cuts the curve, as `mortonPartition` cuts an octree's.

Nothing else changes. Each cell keeps its geometry bit for bit and its faces
and neighbours in their order, so an explicit run and a fixed number of
Jacobi sweeps give the given order's numbers bit for bit, and a Krylov solve,
whose sums run over the cells in the new order, agrees to round-off.
`domainCellId` keeps each cell's given number, so a restart file written in
one order is read by a run in another, and a decomposed run of the renumbered
grid is its serial run. An index `c` into the grid is a place in the new
order: OpenFOAM's decomposition, `readCellDecomposition(case)`, is in the
file's, and `owner[domainCellId.(Ref(grid), 1:grid.nInteriorCells)]` puts it
in the grid's. A case read rank by rank, `readDecomposedPolyMesh`, keeps its
pieces' order.

## Meshes of blocks

A `BlockMesh` states a mesh as OpenFOAM's `blockMesh` does: a matrix of corners,
one row each, whose columns fix the dimension, and blocks stated by their
corners' indices, counted from 1.

```julia
v = [0.0 0.0; 0.6 0.0; 0.0 0.2; 0.6 0.2; 3.0 0.2; 0.0 1.0; 0.6 1.0; 3.0 1.0]
mesh = Oblique.BlockMesh(v,
  [Oblique.MeshBlock((1, 2, 4, 3), (48, 16)),
   Oblique.MeshBlock((3, 4, 7, 6), (48, 64)),
   Oblique.MeshBlock((4, 5, 8, 7), (192, 64))];
  patches = [:inlet    => [(1, 3), (3, 6)],
             :outlet   => [(5, 8)],
             :bottom   => [(1, 2)],
             :top      => [(6, 7), (7, 8)],
             :obstacle => [(2, 4), (4, 5)]])
grid = Oblique.UnstructGrid(mesh)
```

| name | what it is |
|---|---|
| `BlockMesh(corners, blocks; edges = [], patches = [], defaultPatch = :defaultFaces, periodic = [])` | the mesh: the corners, the blocks, the curved edges, each patch a name and the block sides it covers, and the periodic pairs of patches |
| `MeshBlock(corners, cells; grading = 1)` | a block: its corners in `blockMesh`'s order, its cells along each axis, and its grading |
| `ArcEdge(a, b, through)` | the arc from corner `a` through a point to corner `b`, divided at equal angles |
| `PolyLineEdge(a, b, points)` | straight segments from `a` through `points` to `b`, divided by length along them |
| `CurveEdge(a, b, x)` | a function `x(s)` from corner `a` at `s = 0` to corner `b` at `s = 1`, divided in `s` |

- **A block's corners** run as `blockMesh`'s do: in 1D in increasing position;
  in 2D anticlockwise, the first axis from corner 1 to 2 and the second from 1
  to 4; in 3D the lower face anticlockwise seen from above, then the upper face
  over it, the third axis from 1 to 5. A block that runs the other way is
  refused, and so is a repeated corner: there are no wedges. Blocks join where
  they share corners, and an edge they share must be divided alike by each.
- **A side** in a patch is named by its corners in any order: one in 1D, two in
  2D, four in 3D. The boundary faces no patch names form the group
  `defaultPatch`, which needs a condition too. Two boundary sides in one place
  but of different corners are refused unless both are named, which makes a
  wall of no thickness.
- **`grading`** is OpenFOAM's: an axis's ratio of its last cell to its first, or
  a list of sections `(length, cells, ratio)` whose fractions are relative, as
  `grading = (1, [(1, 1, 4), (1, 1, 0.25)])`, which grades the second axis
  toward both ends. A number or a list grades every axis alike, a tuple each
  its own way. A block running along a shared edge the other way states the
  inverse ratio.
- **An edge** is straight unless stated, once and from either end, as a curved
  edge between corners a block joins. A block's interior is the transfinite
  interpolation of its edges, the point `blockMesh` itself computes, so a 2D
  O-grid round a cylinder is four blocks with arcs on their inner edges. In 3D a
  face between curved edges is that interpolation's surface, not projected
  onto a body.
- **A periodic pair** `(:a, :b)` needs no translation stated: it is the
  difference of the two patches' centres.

The cells are numbered block by block, the first axis fastest, and a patch's
faces come in the order `blockMesh` lists them, so a mesh stated from a
`blockMeshDict` has OpenFOAM's cells, numbered alike. Printing a `BlockMesh`
lists its blocks, its curved edges and the faces each group will hold.
Graded blocks make long thin cells, which `PISO`'s default velocity correction
holds. `forward_step_2D.jl`, `flat_plate_2D.jl`, `cylinder_incompressible_2D.jl`
and `backward_step_2D.jl` run meshes of blocks.

## The octree

`OctreeGrid(x0, x1; level)` is a uniform quadtree or octree of `2^level` cells
along each axis, the box of the same cells bit for bit in its geometry.
`maxLevel` and `refine(centroid, level) -> Bool` refine it where a function
says, up to `maxLevel`; neighbouring cells then differ by at most one level, a
2:1 balance the builder enforces, and a coarse cell beside finer ones has a face
for each. `verbose = true` reports what the balance added. `periodic` takes one
`Bool` per axis, and the tree reaches across those sides through a halo
`haloDepth` deep.

The octree is the mesh that takes cut cells, in
[Bodies the mesh does not fit](bodies.md), and the one that follows a solution, in
[Adaptive meshes](adaptation.md). A
uniform tree costs more a step than the box of the same cells, so a mesh that
never refines is better as a box.

## Quality

`meshQuality(grid)` measures any grid as OpenFOAM's `checkMesh` does, by its
definitions: the faces' non-orthogonality, largest and mean, in degrees; their
largest skewness; the cells' largest aspect ratio; the smallest and mean ratio
of volumes across a face; and the smallest, largest and total volume, with
where each worst value is. A boundary face counts toward the skewness alone.
It is a collective. Displayed, at the REPL or by `display`, it gives a short
report; its fields hold the numbers.

```julia
display(Oblique.meshQuality(grid))
```
