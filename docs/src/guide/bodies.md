# Bodies the mesh does not fit

```@meta
CurrentModule = Oblique
```

A body is described by an implicit function, negative inside the solid and
positive in the fluid, and put into a mesh that was not built around it. Two
methods take it: **cut cells** on an octree, which cut each cell the surface
crosses along the surface, and the **ghost-cell wall** on a 2D box, which
blocks the cells inside the solid and fills those beside the fluid by
reflection.

## The geometry

| name | the solid |
|---|---|
| `Halfspace(point, normal)` | the side of a plane away from `normal`, which points into the fluid |
| `Sphere(centre, radius)` | a disc in 2D, a ball in 3D |
| `Box(lo, hi)` | an axis-aligned box |
| `Cylinder(centre, radius, axis)` | in 3D, a cylinder infinite along the axis `axis` |
| `CSGUnion(a, b)`, `CSGIntersect(a, b)`, `CSGDiff(a, b)` | the union, the intersection, `a` without `b` |
| `CSGComplement(a)` | the outside of `a`: a pipe's bore is the complement of a disc |
| `Translated(a, shift)`, `Rotated(a, rows, centre)` | `a` moved, or turned by the rotation matrix of the given rows about `centre` |
| `Tagged(a, tag)` | `a`'s surface labelled `tag`, so one body can carry several named surfaces |
| `SampledGeometry(phi, x0, x1; tags)` | a level set sampled on a uniform lattice over the box from `x0` to `x1` |

A primitive takes `tag = n` too. The tag of a point on a combined body's
surface is that of the primitive whose surface it is, and `names` maps tags to
the boundary groups:

```julia
pipe = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(c, rInner), 1),
                    Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(c, rOuter)), 2))
Oblique.embedBoundary!(grid, pipe; names = Dict(1 => :bore, 2 => :skin))
```

A `SampledGeometry` is interpolated multilinearly between its samples, so a
feature thinner than their spacing is not in it, and the body must lie strictly
inside the sampled box.

## Cut cells

```julia
grid = Oblique.OctreeGrid(x0, x1; level, maxLevel, refine, haloDepth = Oblique.embeddedHaloDepth(problem, scheme))
Oblique.embedBoundary!(grid, geom; names = :body, redistribute = true)
Oblique.setBC!(grid, :body, Oblique.SlipWall())
```

`embedBoundary!` cuts the body into an `OctreeGrid`: a cell the surface
crosses keeps the part in the fluid, its volume and its faces' areas cut to
it, and gains a wall face along the surface, which joins the boundary group
`names`; a cell inside the solid leaves the mesh. Nothing else in the solver
changes, so every condition, scheme and physics runs on a cut mesh as on any
other.

- **Small cells**: a cut can leave a cell a tiny fraction of its box, whose
  explicit step would be tiny too. **State redistribution** merges each small
  cell's update with its neighbours', conserving, so the run keeps the step of
  the uncut cell. It is on by default, `redistribute = true`; heat conduction
  and incompressible flow, whose steps are implicit, pass `redistribute =
  false`. `cutReport(grid.cut).minFraction` is the smallest cell's fraction,
  worth looking at before a run; it does not grow with refinement.
- **Accuracy**: a cut cell reconstructs at first order. At a wall that holds
  a value, a temperature or a velocity, a second-order answer needs
  `faceGradient = Corrected()`, since a cut cell's value lives at the centroid of
  its fluid part.
- **A uniform flow** past a body stays uniform to round-off, and mass is
  conserved to round-off with a slip wall.
- **The body** is part of the grid: it is cut again through every regrid, and a
  decomposed run cuts it on every rank alike, every owned cell the serial
  run's bit for bit. `embedBoundary!` is a collective, and a decomposed or
  adaptive cut mesh needs `haloDepth = embeddedHaloDepth(problem, scheme)`. A
  restart records the body and refuses another.
- **Refinement**: an adaptation that should refine at the body takes
  `GeometryCriterion(geom)` beside its flow criterion,
  `MaxCriterion(GeometryCriterion(geom), LohnerCriterion(...))`.

A surface name that collides with a side of the domain, and a body that cuts
no cell, are refused.

## The ghost-cell wall

```julia
lo, hi = [1/32, 1/32], [31/32, 31/32]             # the fluid's box, a cell inside the grid's
geom = Oblique.CSGUnion(Oblique.Halfspace(lo, [1.0, 0.0]; tag = 1), Oblique.Halfspace(hi, [-1.0, 0.0]; tag = 1),
                    Oblique.Halfspace(lo, [0.0, 1.0]; tag = 1), Oblique.Halfspace(hi, [0.0, -1.0]; tag = 1),
                    Oblique.Sphere([0.5, 0.5], 0.2; tag = 2))
grid, markers = Oblique.CartesianGridBlocked([32, 32], [0.0, 0.0], [1.0, 1.0], geom;
                                         names = Dict(1 => :walls, 2 => :body))
Oblique.setBC!(grid, :walls, Oblique.SlipWall())
Oblique.GhostCellWall(grid.boundaryGroup[:body], grid, geom)
```

blocks every cell of a 2D box whose centroid is in the solid. The blocked cells
are the domain's whole boundary, so the solid must enclose the fluid: here four
half-spaces wall off a margin of one cell, their own group beside the body's.
`GhostCellWall` then fills each blocked cell of the body beside the fluid from
the flow at its mirror image through the surface, with the normal velocity
reversed. It imposes the surface's own normal
through the ordinary face flux, so a flow along an inclined wall stays along
it, but mass leaks through the wall at about 1e-3, which does not reliably
converge away. It runs on a serial, static mesh, under
`boundary = CellBoundary()`; a regrid and a device refuse it.

Blocked without the ghost-cell wall, with `SlipWall()` on the group, the body
is a staircase, which conserves mass exactly but whose surface is the wrong
length at every resolution: a circle's staircase is 4/π times as long.
`cylinder_shock_walls_2D.jl` compares the three on one cylinder: only cut
cells give both a mass balance at round-off and a drag that converges.
`wedge_cut_2D.jl`, `heat_pipe_cut_2D.jl`, `bow_shock_2D.jl` and the cylinders
and sphere examples run on cut cells.

[Embedded boundaries](../methods/embedded.md) derives the cut geometry and state redistribution.
