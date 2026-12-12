# Reconstruction

```@meta
CurrentModule = Oblique
```

A finite-volume cell holds its average. A stage of second order or higher
reconstructs, from the averages, a state on each side of every face, and the
face flux is taken between the two. This page describes the reconstructions,
what keeps them bounded, and the limiters and sensors that act on the fluxes
after.

## Limited slopes

A second-order face state extrapolates the cell's value along a limited slope,

```math
u_f = u_c + \phi\, \nabla u_c \cdot (x_f - x_c),
```

measured from where the cell's value lives, the centroid or a cut cell's fluid
centroid. The variables reconstructed are the conserved ones or, with
`PrimitiveVars()`, density, velocity, pressure and the scalars.

### Along each axis

The 1D limiters take the slope from the two one-sided differences along an
axis, ``a = u_c - u_{c-1}`` and ``b = u_{c+1} - u_c``, as ``\psi(r)`` times the
reference difference:

| limiter | ``\psi(r)`` |
|---|---|
| minmod | ``\max(0, \min(1, r))`` |
| superbee | ``\max(0, \min(1, 2r), \min(2, r))`` |
| MC | ``\max(0, \min(2, 2r, (1 + r)/2))`` |
| van Leer | ``(r + \lvert r\rvert)/(1 + \lvert r\rvert)`` |
| van Albada | ``(r^2 + r)/(r^2 + 1)`` |
| OSPRE | ``\tfrac32 (r^2 + r)/(r^2 + r + 1)`` |
| Chakravarthy-Osher | ``\max(0, \min(2, r))`` |
| generalised minmod, `GenMinmod(theta)` | ``\max(0, \min(\theta, \theta r, (1 + r)/2))`` |
| unlimited | ``(1 + r)/2``, the central difference |

A limiter with the symmetry ``\psi(r) = r\,\psi(1/r)`` is written as a
rearrangement, the smaller difference the reference, so a mirrored field is
reconstructed as its mirror; Chakravarthy and Osher's lacks it, and takes the
right difference. On uneven spacing, a graded box or a duct, the right
difference is scaled to the left spacing, ``\psi(a, b\, h_L/h_R)/h_L``: every
limiter being homogeneous, that is the limited pair of one-sided slopes, and a
linear field keeps its slope under each. Only minmod keeps every face value
between its cell's neighbours whatever the spacing.

That is the ratio `AlongLine()`, every 1D limiter's default: ``r`` from the
cell's two neighbours along the axis, one slope for both of the cell's faces.
The other ratio a driver may state, `UpwindGradient()`
[JasakWellerGosman1999](@cite), [DarwishMoukalled2003](@cite), runs on every
mesh. It is formed at each face from the cell ``U`` the face's state is taken
from, the cell ``D`` across it and ``U``'s gradient ``G_U``, the ratio's own,
the face neighbours' least squares unless it states another:

```math
r = \frac{2\, d \cdot G_U}{u_D - u_U} - 1, \qquad
u_f = u_U + \frac{2\,\psi(r)}{1 + r}\, G_U \cdot (x_f - x_U),
```

``d`` the vector from ``U``'s value location to ``D``'s and ``x_f`` the
face's centroid. In the compressible space each of a face's two states is
formed so, each from its own cell, whatever the flow's direction; a cell's
faces take different factors, so a cell keeps no slope, and `MUSCLHancock`,
whose corrector reuses its predictor's, refuses it.

The factor ``2\psi(r)/(1 + r)`` is the limited increment along ``d``,
``\psi(r)(u_D - u_U)/2``, over the unlimited one, ``d \cdot G_U / 2``, and it
scales the gradient's whole increment to the face's centroid. A linear field
has ``r = 1``, where every limiter's ``\psi`` is one, so it is reconstructed
exactly at every face of every mesh. On a uniform line with the central
gradient, ``2\, d \cdot G_U = u_D - u_{UU}`` and the centroid is halfway along
``d``, so ``r = (u_U - u_{UU})/(u_D - u_U)`` and
``u_f = u_U + \psi(r)(u_D - u_U)/2``: the ratio along the line, the gradient
standing for the cell behind ``U``, which a mesh need not have. In the
limited-pair form above, with ``a = 2\, d \cdot G_U - (u_D - u_U)`` for the
difference behind ``U`` and ``b = u_D - u_U``, the factor is
``\psi(a, b)/(d \cdot G_U)``, the same function of the pair as along a line,
so every limiter keeps its own ``\psi``, and Chakravarthy and Osher's takes the
face's own difference ``b`` as its reference, mirror-symmetric where along a
line it is not. Where ``|d \cdot G_U|`` is no larger than the round-off of
``b`` the factor would be a ratio of round-offs and the face takes no
increment; a TVD limiter's pair of opposite signs gives none anyway.
`Unlimited` takes the gradient's increment itself.

Jasak, Weller and Gosman's own form, OpenFOAM's, is
``u_f = u_U + \psi(r)\, \lambda\, (u_D - u_U)``, ``\lambda`` the face's linear
weight along ``d``: the increment to the point of the line between the cells,
which stays between the two cells' values but misses a linear field by the
centroid's offset from that line, up to 0.09 of ``|G| |d|`` across a refined
tree's coarse-fine faces and 0.2 to 0.35 on OpenFOAM's polyhedra. The two are
one where every face's centroid lies on the line between its cells, as on the
box and OpenFOAM's meshes of square cells. The price of exactness is that the
increment's part across that line is limited by the line's ratio alone. The
ratio is as good as the gradient's stand-in for the cell behind ``U``: the face
neighbours' least-squares gradient, the central difference on a line, keeps a
uniform line TVD, and a wide stencil's smoothed slope does not; on Woodward
and Colella's forward step it took a cell at the step's corner to a non-finite
state at the start, where the face neighbours' ran. That is why the gradient
is the ratio's and not the space's, which drivers state wide for Barth and
Jespersen's limiter, and why its default is the face neighbours': the wide one,
`UpwindGradient(gradient = LeastSquares(WideNeighbours()))`, is there to be
compared.

A cell beside a condition takes the condition's ghost as the cell across its
face to it, its state the one the condition states at the cell's mirror image.
Under `FaceBoundary` the ghosts across its faces are samples of its
least-squares gradient too, standing for the cell behind it toward the flow,
as a condition's face value enters OpenFOAM's gradient: fitted to the cells
with a state of their own alone, the gradient of a cell beside a wall is fitted
to the cell across from the wall, its ratio there one whatever the flow, and
its faces' states no longer average to its value. The gradient then loses its
components along the normals of zero gradients' faces, as the slope limiters'
slopes do, and the cell reconstructs at first order on all its faces where any
of its face states would be unusable. A mirror ghost makes the wall's face the
cell's own value in every variable the mirror keeps, as OpenFOAM's zero
gradient does. Under `CellBoundary` such a cell is first order, and a cut cell
is first order under either.

### On any mesh

The multidimensional limiters scale a least-squares gradient by one factor
``\phi \in [0, 1]`` so that the cell's extrapolated values at a set of points
stay within the range ``[u_{\min}, u_{\max}]`` of the cell and its wide
neighbours. The points are a strategy of the limiter: its vertices,
`Vertices()`, the default, in 1D its neighbours' centres; or the centroids of
its faces, `FaceCentroids()`, OpenFOAM's `cellLimited`, where a flux taken at
each face's centroid reads its states. A linear reconstruction takes its
largest and smallest values over a convex cell at vertices, so the vertices
limit harder. Barth and Jespersen's
[BarthJespersen1989](@cite) takes, at each point ``x_p`` with
``\Delta_2 = \nabla u \cdot (x_p - x_c)``,

```math
\phi_v = \min\Bigl(1, \frac{u_{\max} - u_c}{\Delta_2}\Bigr) \text{ for } \Delta_2 > 0,
\qquad
\phi_v = \min\Bigl(1, \frac{u_{\min} - u_c}{\Delta_2}\Bigr) \text{ for } \Delta_2 < 0,
```

and the smallest over the points. Venkatakrishnan's [Venkatakrishnan1995](@cite)
makes it smooth,

```math
\phi_v = \frac{(\Delta_1^2 + \varepsilon^2)\Delta_2 + 2\Delta_2^2 \Delta_1}
              {\Delta_2 (\Delta_1^2 + 2\Delta_2^2 + \Delta_1\Delta_2 + \varepsilon^2)},
\qquad \varepsilon^2 = (K h)^3,
```

``\Delta_1`` the bound's distance from ``u_c`` and ``h`` the farthest point's,
so a smooth extremum is spared more as ``K`` grows. With
``\varepsilon = 0`` and ``r = \Delta_1 / \Delta_2`` it is OpenFOAM's
`Venkatakrishnan` gradient limiter, ``(r^2 + 2r)/(r^2 + r + 2)``, as
``\min(1, r)`` is its `minmod`.

The range may be widened: `coefficient = k`, in ``(0, 1]``, OpenFOAM's
coefficient of `cellLimited` and `cellMDLimited`, moves each end out by
``(1/k - 1)`` times the range's width,

```math
u_{\max} \leftarrow u_{\max} + (1/k - 1)(u_{\max} - u_{\min}), \qquad
u_{\min} \leftarrow u_{\min} - (1/k - 1)(u_{\max} - u_{\min}),
```

as OpenFOAM's `cellLimitedGrad.C` adds `(1.0/k_ - 1.0)*(maxVsf - minVsf)` to the
range's distances from the cell. One, the default, is the range itself;
OpenFOAM's zero, which skips the limiter, is `Unlimited()` here.

**Direction by direction.** `MultiDirectional(BarthJespersen(...))`, OpenFOAM's
`cellMDLimited`, visits the limiter's points in turn, the cell's faces or
vertices in the cell's order of them, and at a point whose increment passes the
bound removes only the excess along that point's offset ``d = x_p - x_c``:

```math
\nabla u \leftarrow \nabla u + \frac{(u_{\max} - u_c) - d \cdot \nabla u}{|d|^2}\, d
\quad \text{where } d \cdot \nabla u > u_{\max} - u_c,
```

and likewise toward ``u_{\min}``, OpenFOAM's
`g + dcf*(maxDelta - extrapolate)/magSqr(dcf)`. The rest of the gradient is
kept, so a slope along a front is not cut by a bound across it. A later point's
correction can move an earlier point's value, so the bound holds at each point
as it is visited. On a box every pair of offsets is parallel or orthogonal, and
the corrections commute: a blast is mirror-symmetric to round-off. Across a
coarse-fine face two sub-faces' offsets are neither, the result depends on
their order, and a blast on a refined tree kept its symmetry to 2e-11 where one
factor keeps it to round-off. The order is the cell's own, so every rank count
takes it alike. Venkatakrishnan's smooth factor also scales an increment within
the bound, so taken point by point its corrections do not commute even on a
box: a blast at rest lost its mirror symmetry by 2e-7, and the pairing is
refused.

OpenFOAM's range is the face neighbours' and the boundary faces' values, and
Oblique's the wide neighbours', the corner neighbours included. Beside a condition
the compressible space's range holds the condition's ghost (below), and PISO's
the value at each of the cell's faces to the condition,
``(u_c + u_g)/2`` for its ghost ``g``, the value the condition's relation states
at the face, as OpenFOAM's takes a boundary face's patch value
([Incompressible flow](incompressible.md)). Under Barth and
Jespersen's bound a linear field passes at either set of points on every mesh,
by one factor or by direction, its values there within its neighbours' range
wherever the least-squares gradient is exact; Venkatakrishnan's factor is below
one where an increment passes half the bound's distance, a linear field's
included.

### Beside a boundary

Under `FaceBoundary()`, a cell beside a condition's face takes a one-sided
slope, from the cells on its own side: a 1D limiter the limited pair of the
differences on its side, a multidimensional one a gradient over the cells with
a state of their own, limited at its points against an envelope that holds
the ghost of every condition but an opening that answers at its faces, as a
mirror bounds a cell at a plane of symmetry. At the faces' centroids the point
on a condition's face reads that envelope, as a vertex on the face does: beside
a slip wall or a zero gradient the ghost holds the cell's own state, the face's
value OpenFOAM's range takes, and a blast between slip walls is the same to
every digit either way. Beside such an opening the slope's
parts along the opening and along its normal are limited apart: along it at the
points toward the opening, and the normal part only where the cell stands out
from all its neighbours along the opening. One factor for the whole slope cut a
real normal slope on the sign of a round-off along a flow uniform there, and
broke the bow shock's mirror symmetry.

A zero gradient also takes the normal component off the slope of the cell
beside it before the limiter, since a slope along its normal puts at its face a
jump its ghost does not state: the wake of a cylinder started impulsively at
Mach 6 drew a jet in along its axis. A cell keeps its slope only if every face
state it extrapolates is usable, and otherwise reconstructs at first order on
all its faces. A cut cell keeps none, its wall being first order by design.

## WENO

On the box, the weighted essentially non-oscillatory reconstructions are fifth
order along each axis. A face state is its cell's value plus the weighted mean
of three candidates' corrections, each a parabola through three cells of the
five-cell stencil, so a uniform state passes exactly:

```math
u_{i+1/2} = u_i + \sum_{k=0}^{2} \omega_k\, (q_k - u_i), \qquad
\omega_k = \frac{\alpha_k}{\sum_j \alpha_j}.
```

Jiang and Shu's weights [JiangShu1996](@cite) are
``\alpha_k = d_k / (\varepsilon + \beta_k)^2``, ``d = (1, 6, 3)/10`` the linear
weights and ``\beta_k`` the candidates' smoothness. Borges et al.'s WENO-Z
[Borges2008](@cite) takes
``\alpha_k = d_k \bigl(1 + (\tau/(\beta_k + \varepsilon))^2\bigr)``,
``\tau = |\beta_0 - \beta_2|``, the power 2 of Don and Borges, which keeps fifth
order where a smooth field's derivative vanishes. Fu, Hu and Adams' TENO
[FuHuAdams2016](@cite) keeps each candidate at its linear weight or drops it:

```math
\gamma_k = \Bigl(1 + \frac{\tau}{\beta_k + \varepsilon}\Bigr)^6, \qquad
\delta_k = \begin{cases} 0 & \gamma_k / \sum_j \gamma_j < C_T \\ 1 & \text{otherwise}\end{cases},
\qquad \omega_k = \frac{d_k \delta_k}{\sum_j d_j \delta_j},
```

so a resolved field sees the linear fifth-order scheme bit for bit, whose only
dissipation is its upwind bias. The small constant ``\varepsilon`` is
``10^{-6}`` times the square of the stencil's largest value, so the data's
units do not decide how small a wiggle is. A candidate that would read past a
cell holding no state of its own is dropped and the others renormalised, so
beside a condition the stencil falls to two candidates and then one. With one
flux at each face's centroid a WENO is second order in 2D and 3D, the face's
point value standing for its mean, but several times nearer than a limited
reconstruction at practical meshes.

**The characteristic projection** reconstructs the conserved variables
projected on the eigenvectors of the face's mean state, each characteristic
correction taken back and added to the cell's state, so a uniform state still
passes. A physics states its eigenvectors; the flow's are Roe's waves with its
scalars and a reacting gas's composition. It removes the oscillations a
component-wise WENO leaves at a contact and behind a shock, for 1.15 to 1.3
times the step's cost, and is the form that keeps the pressure bounded under
HLLC-LM at low Mach number.

## CENO

On every mesh in 2D and 3D, CENO [IvanGroth2014](@cite) fits in each cell a
quadratic about its centroid that keeps the cell's average,

```math
u(x) = u_c + g \cdot r + \tfrac12 \bigl(r^T H r - H : M_c\bigr), \qquad r = x - x_c,
```

``M_c`` the cell's second moments about its centroid. The constraint costs
nothing: a neighbour's average of the quadratic is
``u_c + g\cdot d + \tfrac12 H : (M_j + d d^T - M_c)``, ``d`` the offset of its
centroid, so ``g`` and ``H`` are an unconstrained least-squares fit to the
stencil's averages, its normal equations solved by a Cholesky factor on the
stack, the rows scaled by the cell's length so the gradient's and the Hessian's
columns are of one size. A mesh must state its moments exactly: with the box's
``h^2/12`` a quadratic is reproduced to round-off.

A cell takes the quadratic where Ivan and Groth's smoothness indicator,
``\alpha/(1 - \alpha)\, (N - K)/(K - 1)``, ``\alpha`` the share of the stencil's
variation the fit explains, reaches the cutoff for every variable and every face
state it extrapolates is usable; otherwise it takes the limited fallback's
slope. One decision a cell: decided variable by variable, a mirrored pair of
cells beside a shock took different branches in different variables, and the
Mach 6 bow shock never settled.

## CWENOZ

CWENOZ [LevyPuppoRusso1999](@cite) [SempliceCocoRusso2016](@cite)
[CraveroSempliceVisconti2019](@cite) blends CENO's quadratic, variable by
variable, with a linear fit on each quadrant, or octant in 3D, about the cell.
The quadratic is split as ``P_{opt} = d_0 P_0 + \sum_k d_k P_k``, ``d_0`` the
`centralWeight` and the rest shared alike, and the reconstruction is

```math
P = \sum_k \omega_k P_k = \frac{\omega_0}{d_0} P_{opt}
  + \sum_{k \ge 1} \Bigl(\omega_k - \frac{\omega_0 d_k}{d_0}\Bigr) P_k,
\qquad
\alpha_k = d_k \Bigl(1 + \Bigl(\frac{\tau}{I_k + \varepsilon}\Bigr)^p\Bigr),
\quad \tau = \Bigl|\sum_k I_k - n I_{opt}\Bigr|,
```

``I_k`` Jiang and Shu's indicators and ``\tau`` Cravero et al.'s global one. A
blend is still a quadratic about the centroid, so it fills the slope and
Hessian the faces read, and every polynomial keeping the cell's mean, so does
the blend. A neighbour counts in every sector it reaches into, by the half width
of its moments, ``\sqrt{3 M_{aa}}`` along each axis, so a coarse neighbour beside
a refined cell does not leave a sector empty; a sector with fewer than ``D``
cells is dropped.

The weights were chosen on the isentropic vortex, a blast and the Mach 6 bow
shock. Past ``d_0 = 0.9`` the quadratic leaks into the shock, and AUSM+'s bow
shock stood 5.4% short with a flat nose at 0.95; 0.85 is the default. The
power is a trade the bow shock does not show: the first keeps a barely resolved
vortex near the quadratic, the square keeps a dye's front within ``10^{-4}`` of
its bounds where the first lets it overshoot by 1%.

## Fluxes at Gauss points

The flux a face wants is its mean over the face; at the centroid it differs by
the curvature of the flux along the face times the face's second moment, second
order whatever the reconstruction. `GaussPoints()` takes the mean of the fluxes
at two points of a face in 2D and four in 3D, each between the two cells'
quadratics there, placed from the face's centroid and second moments: in 2D
Gauss and Legendre's two, at ``l/(2\sqrt3)`` each side of the centroid, in 3D
``\pm u`` and ``\pm v`` in the face's plane with ``u u^T + v v^T = 2 M_f``, on a
rectangle at ``w/\sqrt6`` along each side's axis, a rule exact for a quadratic.
The fluxes are summed in pairs, ``((F_1 + F_2) + (F_3 + F_4))/4``, so equal
fluxes give the flux exactly and a uniform stream is exactly steady. A face
beside a condition or a cut cell keeps its centroid's flux, and so do the
transport terms. With cell averages for the initial state and `SSPRK3`, a wave
converges at third order where the centroid falls to second.

## A mixture's composition

A mixture's partial densities sum to its density, and each is reconstructed on
its own, so a limiter, which acts on each alone, keeps neither the sum nor,
unbounded, each one's sign at a face. Before its flux, a face's partial
densities are scaled to sum to its density, a negative one taken as none
(`faceComposition`), and under a reconstruction of the primitive variables the
mass fractions likewise before the face's energy is formed from its pressure.
Every flux then carries the species on the mass flux, so their fluxes sum to it.
A limited reconstruction of the primitive variables, whose fractions sum to one,
leaves it a rounding; one of the conserved variables changes the face: the
one-step gas run as its two species under Roe's flux and van Leer's limiter in
the conserved variables differs from its own run by 1e-2 at a front on 200
cells, and by round-off in the primitive variables.

## Positivity

Hu, Adams and Shu's limiter [HuAdamsShu2013](@cite) pulls each face flux toward
Rusanov's flux between its two cells' own states, by the least that keeps both
cells' shares of their update at a positive density and pressure. A cell's
update is the mean of its faces' shares,

```math
u_c - \Delta t\, \frac{\sum_g A_g}{V_c} F_f, \quad \text{weighted by } \frac{A_f}{\sum_g A_g},
```

which Rusanov's flux keeps admissible for a step that moves no wave across the
cell, the density linear and the pressure concave along the line between the
two fluxes. The floors are ``\sqrt{\epsilon}`` of the cell's own density and
pressure, and a face whose shares keep them is left as it was, bit for bit, so a
smooth flow and an ordinary shock tube are unchanged. The shares are of the
state the stage's update is applied to, a predictor's under MUSCL-Hancock and
the midpoint rule: limited against the corrector's cells instead, 31 of 72
parting streams failed. WENO-Z in the conserved variables, which takes a cell
negative on Toro's 123 tube, then runs it with every density and pressure
positive, down to ``10^{-19}`` in the vacuum.

A mixture's partial densities are linear in the state, as the density is, and
Rusanov's flux keeps each non-negative, its dissipation's coefficient bounding
the flow's speed; so each is a further bound on the factor, its floor
``\sqrt{\epsilon}`` of the cell's own, a species the cell lacks held at none.
Hydrogen and argon driving oxygen and argon under WENO-Z on the
characteristics took a stage's partial density to ``-2.2 \times 10^{-4}``
without the limiter, and with it to ``-3.5 \times 10^{-19}``, the rounding of
the partial densities beside it.

## The hybrid

`Hybrid(central, sensor)` gives a face between two cells holding a state, which
every sensor passes, the central flux of its cells' own states, and leaves the
space's flux of reconstructed states at the others. Ducros' sensor
[Ducros1999](@cite), its numerator the compression alone so an expansion runs
central [HendricksonKarthaCandler2018](@cite), is

```math
\theta = \frac{\max(-\nabla\cdot u, 0)^2}{(\nabla\cdot u)^2 + |\nabla\times u|^2 + (c/1000h)^2},
```

a face passing where both cells' values lie below the threshold. On decaying
compressible turbulence at a turbulent Mach number of 0.6 against a finer run,
Ducros' sensor alone kept the energy within 3.8% and the spectrum within 3.5%,
where TENO was 4.9% and 13.5% off and WENO-Z 14% and 32%. Its central part is
second order, so where the mesh does not resolve the smooth part, TENO's own
sensor beside it makes the run TENO's.
