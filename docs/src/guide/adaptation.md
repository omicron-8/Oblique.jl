# Adaptive meshes

```@meta
CurrentModule = Oblique
```

An `OctreeGrid` built with `maxLevel > level` can follow the solution: every
few steps it is rebuilt around the state, refined where a criterion asks and
coarsened where it no longer does, and the state is carried onto the new mesh.

```julia
grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5, maxLevel = 8)
adaptation = Oblique.Adaptation(
    criterion    = Oblique.LohnerCriterion(state -> view(state.V, :, L.iP)),
    minLevel = 5, maxLevel = 8, refineAbove = 0.04, coarsenBelow = 0.01,
    bufferLayers = 2, interval = 4)
integ = Oblique.init(problem, scheme, grid; ws, control,
                 callbacks = (output, Oblique.Regrid(adaptation)))
```

## The adaptation

`Adaptation(; criterion, maxLevel, minLevel = 0, refineAbove = 0.7,
coarsenBelow = 0.3, bufferLayers = 1, interval = 1, prolongation =
LimitedLinear())`:

- **`criterion`** gives each cell an indicator, below.
- **`refineAbove` and `coarsenBelow`** are a band: a cell refines above the one
  and coarsens below the other, and between them keeps its level. With one
  threshold a cell near it would refine and coarsen in turn.
- **`minLevel` and `maxLevel`** bound the levels. Build the grid with the finest
  level the adaptation may reach, since `maxLevel` may not exceed the grid's.
- **`bufferLayers`** grows the refined region by that many layers of cells
  around everything flagged, so a feature that moves between regrids stays on
  fine cells.
- **`interval`** is how many steps lie between regrids. The regrids fall on the
  run's step count, so a continued run regrids on the same steps.
- **`prolongation`** is what a refined cell inherits: `LimitedLinear()`, second
  order and conserving, or `PiecewiseConstant()`, its parent's value. A
  coarsened cell takes its children's volume-weighted mean. A mixture's density
  and its species' partial densities are limited by one factor, so they still
  sum to it.

Coarsening needs every sibling to agree, and the 2:1 balance only adds
refinement. A uniform state survives a regrid exactly, and a cell that does
not change is copied.

## The criteria

A criterion's field is a function of the run's state, `state -> view(state.V,
:, L.iP)` for the pressure:

| criterion | indicator |
|---|---|
| `LohnerCriterion(field; epsilon = 0.01)` | Löhner's: the field's second difference over its first, dimensionless, near 1 at a discontinuity whatever its strength |
| `JumpCriterion(field)` | the largest jump of the field to a neighbour, over its largest anywhere |
| `FunctionCriterion((x, level) -> value)` | a function of a cell's centroid and level |
| `GeometryCriterion(geom; layers = 1)` | near a body's surface, within `layers` cells |
| `MaxCriterion(a, b, ...)` | the largest of several: refine where any asks, coarsen only where all agree |

Choose the field by what must be followed: the density for a contact, which
the pressure does not see; the pressure for a shock. Löhner's `epsilon` filters
ripples: too small, and they keep fine cells long after the feature has passed.
At a body the criterion must see both the body and the flow,
`MaxCriterion(GeometryCriterion(geom), LohnerCriterion(...))`; refining only at
the body is worse than not refining.

## Starting refined

A regrid changes a cell by at most one level. To start on a mesh refined
around the initial condition, call `regrid!(integ, adaptation)` a few times at
`t = 0`, setting the initial condition again after each pass, rather than
carrying it from the coarser mesh:

```julia
for pass = 1:(adaptation.maxLevel - adaptation.minLevel)
  st = Oblique.regrid!(integ, adaptation)
  setInitialCondition!(integ)                 # the driver's own
  st.changed || break
end
```

`regrid!` returns what it did: `nRefined`, `nCoarsened`, `nBalance` added by the
balance, `nCells` after and `changed`.

## What carries over

The boundary conditions carry over by name, and the scheme's state is rebuilt
on the new mesh: `PISO` builds its face flux again from the remapped velocity,
and under `BDF2` the step after a regrid is backward Euler's. A cut mesh
regrids with its body cut in again, so a uniform state survives exactly while
the mass moves by the difference in fluid volume. A decomposed run regrids on
every rank at the same step and repartitions, and every owned cell is the
serial run's bit for bit. Every callback after `Regrid` sees the new mesh.

`blast_regrid_2D.jl`, `shock_bubble_2D.jl`, `wedge_cut_2D.jl` and the shedding
run of `cylinder_incompressible_2D.jl` adapt.

[The octree and adaptation](../methods/adaptation.md) describes the regrid.
