# Embedded boundaries

```@meta
CurrentModule = Oblique
```

## The geometry

A body is an implicit function, ``\phi(x) < 0`` in the solid, its gradient a unit
vector out of the solid. Every rank evaluates the same closed form for its own
cells, so a decomposed run computes identical cut geometry with no
communication, and a regrid recomputes it locally. The combinations are trees of
minima and maxima: the sign is exact everywhere, so classification and volume
fractions are exact; the magnitude is only a bound near a join, and the normal
there one-sided. A sampled level set is interpolated multilinearly, its accuracy
the samples' as well as the mesh's, and its Lipschitz constant, which can reach
``\sqrt D``, measured when it is built.

**Classification** settles most cells by proof: with ``L`` the Lipschitz constant
and ``R`` the cell's circumradius, ``\phi(x_c) > LR`` means uncovered and
``\phi(x_c) \le -LR`` covered, one evaluation; only cells near the surface sample
their vertices. Touching is not cutting, zeros counting as neither sign, or a
mesh-aligned body would be wrapped in spurious cut cells.

## Cut cells

A cut cell needs its fluid volume, each face's aperture, the wall's area vector
and its tag. The identity everything rests on is the discrete divergence theorem,
``\sum_f A_f n_f = 0`` over the cut faces and the wall, held bit for bit: the
wall's area vector is defined as the exact negation of the mesh faces' sum.

- **Apertures** belong to faces, computed once a face from ``\phi`` at its
  corners, so two cut cells sharing a face agree.
- **The volume** is the divergence theorem with the origin on the wall plane
  ``x_0 = x_c - \phi_c n``, where the wall's own term vanishes:
  ``V = \frac1D \sum_f ((\bar x_f - x_0)\cdot n_f) A_f``, exact for a plane.
- **The fluid centroid**, where a cut cell's value lives, and **the wall
  distance** are the same theorem's moments over the mesh faces alone, the
  distance using each aperture's second moment, exact for a plane where the
  midpoint rule was 25% low.

A degenerate cut cell is clamped to ``10^{-9}`` of its volume, and one whose fluid
centroid falls outside its box keeps its value at the box centroid. Freestream
is preserved to round-off, not exactly: unequal apertures make ``A_1 F - A_2 F``
round. After embedding, the solver runs a cut-cell method purely because the
accessors answer differently: the volume is the fluid's, the area the aperture,
the wall a real face with the level set's normal.

## State redistribution

A cut cell keeps a whole cell's surface while losing most of its volume, so its
stable step is the uncut one times its volume fraction, which depends on where
the surface falls, not on refinement. State redistribution
[BergerGiuliani2021](@cite), in its weighted form, earns the uncut step back,
applied after every stage:

1. every cell has a merging neighbourhood ``N_i``, itself if healthy, grown for a
   small cell until it holds a cell's worth of fluid, preferring the fluid along
   the inward wall normal;
2. each neighbourhood is averaged,
   ``\hat Q_i = \sum_{j \in N_i} w_j Q_j / W_i``, ``w_j = V_j/\kappa_j``, ``\kappa_j``
   the neighbourhoods containing ``j``;
3. each cell takes the mean of the neighbourhoods containing it,
   ``Q_j = \frac{1}{\kappa_j}\sum_{i \ni j} \hat Q_i``.

The weighting is the conservation argument: regrouping the double sum gives
``\sum_j V_j Q_j^{new} = \sum_j V_j Q_j`` exactly. Step 3 is a gather, so a
threaded run is the serial one bit for bit, and both steps are written as
corrections about a reference cell, so a uniform state passes exactly. Decomposed,
``\kappa`` is exchanged, an integer surviving exactly, which brings the halo needed
down to twice a neighbourhood's reach. A shock over an oblique wall at a smallest
fraction of ``3.5 \times 10^{-4}`` runs at CFL numbers 0.3 to 1.8, conserving mass
and energy to about ``10^{-16}``.

## The ghost-cell wall

On a blocked box, a covered cell beside the fluid takes the flow at its mirror
image through the surface, by moving least squares exact for a linear field,
written as a correction to the nearest fluid cell so a uniform state reproduces
itself bit for bit, with its normal momentum reversed; a reflection preserves
``|u|^2``, so no thermodynamics is needed. It imposes the surface's
normal through the ordinary flux. The trade, on one inclined channel: a slip wall
on the staircase conserves mass exactly and destroys the tangential freestream; the
ghost-cell wall keeps the freestream exactly and leaks mass at ``10^{-3}``. Cut
cells get both.

Comparing the walls on one body takes care. A blocked box wants the fluid
enclosed by blocked cells, so a tube's walls are part of the body and the box is
larger than the fluid, where an octree takes the domain's conditions directly:
the two have one spacing when ``N = 2^L + 2 n_w``, the wall ``n_w`` cells thick,
and the octree's root box is the blocked grid's fluid. An octree's cells take its
root box's aspect ratio, so a body is compared in square boxes: a shock on cells
twice as wide as tall is another discretisation.
