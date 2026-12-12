# The octree and adaptation

```@meta
CurrentModule = Oblique
```

## The tree

An octree's cell is a box fixed by its integer coordinate and its level, so its
geometry is arithmetic and nothing of it is stored but each face's axis and
owner. A cell's size is the root box's times ``2^{-L}``, built from the
exponent's bits, which is exact, and its centroid ``x_0 + (i + \tfrac12) h``, the
expressions the box evaluates on the same operands: a uniform tree's geometry is
the box's of the same cells bit for bit, and only the order of the faces and of
their sums differs.

A coarse cell beside refined neighbours has a face for each, with the fine area
and centroid, so conservation across a coarse-fine interface is by
construction, with no refluxing, and a uniform stream is exactly steady. The
leaves are stored in Morton order, so an equal cut of the curve is a partition;
[Meshes](../developer/meshes.md) describes the storage.

**2:1 balance** is enforced, not required: a leaf whose face neighbourhood is
more than a level finer is split, to a fixed point, since splitting puts finer
cells beside its own neighbours. It is a statement about faces: a leaf two
levels down at the far side of a neighbour region, touching nothing, once split
the asking cell, stricter than the rule and not evaluable by a rank for its own
cells alone.

A stencil is not adjacency. The corner half of a stencil takes every leaf of a
diagonal region, what a least-squares gradient wants; adjacency, sharing a face
or a corner in integer coordinates, is symmetric where the stencil is not, so
only a pull is evaluable on a decomposed grid, and the regrid's buffer grows
over adjacency.

## The regrid

A regrid chooses a new leaf set from a criterion's indicator, builds it with the
one builder the constructor uses, and remaps the state conservatively. Between
regrids the mesh is immutable.

**The decision is one target level per old cell**, ``L - 1``, ``L`` or ``L + 1``: a
regrid moves a cell by at most one level, so 2:1 balance becomes
``|t_c - t_{c'}| \le 1`` across the old mesh's faces, a relaxation over the old
grid's own adjacency, which a halo exchange can serve. A rank decides for the
cells it owns and reads the rest through the halo, every step a Jacobi sweep:
the indicator exchanged once, the buffer an exchange a layer, the balance until
no rank changes anything. Buffer and balance are monotone, a level only rising,
so what they compute is the least fixed point, the same whatever the visit order
and the rank count. Coarsening needs all ``2^D`` siblings to agree and to be on
one rank, which the partitioner keeps.

**The remap** is written against the two leaf sets. For a region of the new
mesh one query finds the old leaf that is it, a copy; the coarser old leaf
containing it, a prolongation; or every finer old leaf inside it, a restriction.
Restriction is the volume-weighted mean, written as a correction to the first
covering cell,

```math
U = U_0 + \frac{\sum_i (U_i - U_0) V_i}{\sum_i V_i},
```

every term exactly zero where the cells agree, so a uniform state restricts to
itself bit for bit, where a bare mean of four equal values rounds. Prolongation
is free, every distribution of the parent's mean over its children conserving:
piecewise constant, exact both ways; or limited linear, the parent's
least-squares gradient limited by Barth and Jespersen's factor at the children's
centroids, so an overshoot, written into the state and kept, cannot appear. A
regrid that changes nothing is an exact copy.

**Decomposed**, every new value is computed on the rank owning the old cell,
before anything moves, since the prolongation reads the old stencil; the new
partition is an equal cut of the new Morton curve, which barely moves; and the
values travel by the halo's own pack and unpack. The global leaf set is built
transiently and not kept. A decomposed adaptive run equals the serial one bit
for bit on every owned cell.

## Criteria

A criterion returns a dimensionless indicator per cell; thresholds belong to the
adaptation, with a band between refining and coarsening so a cell does not
oscillate.

- **Löhner's indicator** is the second difference over the first, in
  ``[0, 1]``, needing no reduction. It measures smoothness, not size: in a smooth
  region the second difference is ``O(h)`` smaller and falls as the mesh refines,
  at a discontinuity the two are alike and it stays near one. Its ``\epsilon``
  filters ripples; too small, and they keep fine cells near the launch point.
- **The jump criterion** is the largest undivided jump across a face, over its
  largest anywhere, a maximum being exact on any rank count where a sum is not.
  Undivided, it falls as a feature is resolved, where a gradient would refine a
  resolved feature forever.
- **The geometry criterion**, ``\min(1, \ell h_c/|\phi(x_c)|)``, measures the
  surface's nearness in the cell's own width: scale-covariant, so it cannot
  oscillate when the coarsening threshold is at most half the refining one, and
  one on every cut cell.
- **The maximum of several** refines where any asks and coarsens only where all
  agree; a mean would let a half-interested criterion outvote a certain one.

What the examples' runs taught about choosing them:

- **The field decides what the mesh can see.** A contact has no pressure
  signature, so Löhner's indicator on the pressure does not refine a bubble until
  the shock arrives, and buys the cells later on a smeared interface: more cells
  and a median error three times worse. Follow a contact by the density.
- **Löhner's indicator follows smoothness, not size.** At thresholds of 0.2 and
  0.05 the blast's mesh follows the shock while the smooth but unresolved
  expansion behind it stays coarse, and its error reaches the shock, 2.0% against
  the uniform run; at 0.04 and 0.01 the interior is resolved too, and the median
  falls 94 times for 21% more cells. "The mesh follows the shock" is a picture,
  not a verification.
- **``\epsilon`` decides what counts as a ripple.** The indicator is scale-free,
  so a ripple of one part in a thousand scores as a shock does. Launching a shock
  and the mesh's own coarse-fine faces make ripples that are not advected: at
  ``\epsilon = 0.02`` a travelling shock's fine cells stayed at its launch point,
  at 0.06 they were the front.
- **A body and a shock leaving it need both criteria.** Refined at the wedge's
  ramp alone, the shock angle was worse than unrefined (``+0.665°`` against
  ``-0.226°``), the coarse-fine face lying across the shock where it leaves the
  body; refining at both matched a uniform level-8 mesh with 9.8 times fewer
  cells.
- **Buffer layers cover the motion between regrids**: at a CFL number of 0.3 a
  shock moves about a quarter of a fine cell a step, so two layers cover four
  steps; without them a translating front walks off its patch.
- **`minLevel` is what lets a mesh give cells back**: at one below the finest,
  the travelling shock is still tracked and the count only climbs.
- **The initial mesh is adapted to, not remapped onto**: each pass applies the
  initial condition again, since interpolating a coarse discontinuity upward keeps
  its smearing.

What an adaptive mesh saves is cells, not steps: the step is the finest cell's
everywhere, there being no subcycling, which the level diagnostics report.
