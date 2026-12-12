# The finite-volume method

```@meta
CurrentModule = Oblique
```

## The residual

A cell ``c`` of volume ``V_c`` holds the average of the state over it. Its
rate of change is the sum of the fluxes through its faces and its source,

```math
\frac{dU_c}{dt} = -\frac{1}{V_c} \sum_{f \in c} \pm A_f F_f + S_c,
```

the sign by whether the face's normal points out of the cell. A stage
reconstructs the two face states, takes the numerical flux between them in the
face's frame, adds a transport term's flux, and gathers each cell's faces: a
gather rather than a scatter, so a threaded run writes each cell once and is
the serial one bit for bit. The flux and the source stay apart, so an update
reads ``U + \Delta t F + \Delta t S``.

A face's frame is a value made per face: on the box and the octree, whose
normals are axes, a swap of components; elsewhere an orthonormal basis whose
first vector is the normal. A uniform stream is exactly steady on the box and
on a refined octree, whose coarse-fine faces are split, a coarse cell holding
one face per fine neighbour so conservation is by construction; on a cut mesh
the unequal apertures round, and it is steady to round-off.

## The step

The convective step of a cell is the faces' sum of its fastest waves,

```math
\Delta t_c = \frac{2 V_c}{\sum_f A_f s_f},
```

``s_f`` the larger magnitude of the cell's smallest and largest wave speeds
along the face's normal, and the run's step the least over the owned cells
times the CFL number. In 1D it is ``\Delta x/(|u| + c)``; on the box
``1/\sum_d (|u_d| + c)/h_d``, the bound of dimensionally unsplit first-order
upwinding, so a CFL number of one means the same in every dimension. It
replaced the one-direction step ``\Delta x/(|u| + c)``, whose stable limit fell
as ``1/D``: 0.375 on the 3D box, so a 3D run at 0.4 survived only while its
flow varied along one axis.

The largest stable CFL number of a gas at rest perturbed by 2% in a closed box,
under Roe's flux, 400 steps:

| mesh | first order | MUSCL-Hancock |
|---|---|---|
| box 32² | 1.025 | 1.025 |
| skewed unstructured 2D | 1.075 | 1.075 |
| box 12³ | 1.125 | 1.050 |
| hexahedra | 1.175 | 1.175 |
| hexahedra, graded | 1.575 | 1.575 |
| prisms | 1.650 | 1.600 |
| polyhedra | 1.800 | 1.800 |

The face sum overcounts on a cell of many faces, so the irregular cells take
more; every mesh is stable at one. A cut cell takes its uncut box's step, its
wall face left out, which state redistribution earns. A transport model adds
its own limit ([Transport terms](transport.md)).

## Cell gradients

A least-squares gradient fits, over a cell's stencil,

```math
\min_g \sum_j w_j \bigl(g \cdot (x_j - x_c) - (u_j - u_c)\bigr)^2,
```

through its normal equations, a ``D \times D`` system inverted in closed form;
on the example meshes its condition number is two to three, and it agrees with
a QR solve to a few ulps. It is exact for a linear field on any mesh whose
stencil spans every direction, a coarse-fine interface and a cut cell included,
measured from where each value lives. `LeastSquares` weighs every neighbour
alike, ``w_j = 1``; `WeightedLeastSquares` by ``w_j = 1/|x_j - x_c|^2``, so each
counts as a difference quotient. On cells 30 times as tall as wide, graded
across, the unweighted fit let the neighbours along the long side carry the
field's curvature into the derivative across the short one, 0.34 off a
derivative of 2, where weighted it was ``1.2 \times 10^{-3}``. A stencil of too
few directions gives a defined zero gradient, and is recorded.

Green and Gauss's gradient, ``\frac{1}{V_c} \sum_f A_f n_f \bar u_f`` with the
faces' mean values, is exact only where each face's centroid is midway between
its cells': at a hanging node it is 37% wrong at every resolution.

## The gradient at a face

The normal derivative at a face is split as

```math
\frac{\partial u}{\partial n}\Big|_f = w\, (u_R - u_L) + \bar{\nabla u}_f \cdot \bigl(n - w\, d\bigr),
\qquad d = x_R - x_L, \quad w = \frac{1}{d \cdot n},
```

the over-relaxed split, which puts the most into the two-point part an implicit
matrix holds and is the robust choice as the non-orthogonality grows. It is
exact for a linear field on any mesh, provided ``d`` joins the points where the
values live: the first term is ``\nabla u \cdot d/(d\cdot n)`` and the second
cancels it from ``\nabla u\cdot n``, with nothing of the mesh entering. The
correction is written as the scaled tangential residual
``((d \cdot n)\, n - d)\, w``, exactly the zero vector on an axis-aligned face
whatever the coordinates.

`Uncorrected()` keeps the two-point part alone. Measured at the faces touching
a cut cell on an annulus, its error in the normal derivative did not converge
(order 0.2), where the corrected one converges at 2.2, the correction a median
18% of the two-point part at every refinement. A transport term needs the
gradient at a face as a vector: the mean of the two cells' gradients with its
normal component replaced by the corrected normal derivative,
``\bar g + (\partial_n u - \bar g \cdot n)\, n``.

On the box, `CentralFace(4)` and `CentralFace(6)` are the face-normal
derivatives of cell averages from the cells along the normal, at fourth order
``(15 (u_R - u_L) - (u_{RR} - u_{LL}))/12h``. On a uniform box a stencil of
constant coefficients commutes with averaging over a cell, so applied to
averages it gives the averages of the derivative at its order. A face whose
stencil would pass a cell holding no state takes the widest that fits, down to
the two-point difference beside a condition, a closure two orders lower
[Gustafsson1975](@cite): a Fourier mode on a periodic box converges at 4.00 and
5.99, and a slab between held temperatures at third order.

## Ducts

A 1D unstructured mesh whose faces carry a cross-section is a duct, solving the
quasi-one-dimensional equations. A cell's volume and centroid are the section's
integrals by Simpson's rule, exact for a quadratic section. The duct's wall
closes each cell: each face's term in the gather is
``s A_f (F_f - W_c(n_f))``, ``W_c`` the flux through a wall at the cell's state in
that face's frame, a slip wall's pressure for compressible flow. So a gas at rest
in any section stays at rest exactly, mass and energy are conserved to
round-off, a steady state's mass flow is the same through every face, and the
momentum is pushed by the wall. A duct of unit section is the 1D box to
``1.4 \times 10^{-15}`` under every flux. A steady nozzle fed from a reservoir
converges at second order against the exact flow under both boundary
reconstructions, `FaceBoundary`'s error 2 to 26 times smaller.
