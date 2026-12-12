# Incompressible flow

```@meta
CurrentModule = Oblique
```

## The equations

At a constant density ``\rho`` and dynamic viscosity ``\mu``,

```math
\rho\Bigl(\frac{\partial u}{\partial t} + \nabla\cdot(u \otimes u)\Bigr)
  = -\nabla p + \nabla\cdot\bigl(\mu \nabla u\bigr) + f, \qquad \nabla \cdot u = 0,
```

and each passive scalar ``Z``, a quantity per unit mass,
``\partial(\rho Z)/\partial t + \nabla\cdot(\rho u Z) = \nabla\cdot(\rho\kappa\nabla Z)``.
The pressure has no time derivative of its own: it is what keeps the velocity
free of divergence, so a scheme solves for it rather than marching it. The face
flux ``\phi_f``, a volume flux through each face, is state the scheme keeps.

## The operators

Each velocity component's equation is a convection-diffusion operator per unit
volume: a time term ``\sigma``, convection by the face flux, and a two-point
diffusive term. Upwind, each face gives a non-negative coefficient of
``x_c - x_n``, the diffusive weight plus ``\rho`` times any inflow. In the
advective form, the default, a uniform field gives ``\sigma x`` exactly and every
interior row is an M-matrix row dominant by exactly ``\sigma``, whatever the
flux; the conservative form adds the continuity term, ``\rho/V`` times the cell's
net outflow, so the convective fluxes telescope. The two differ by the flux's
divergence, which an exact pressure solve leaves at round-off.

Second-order convection is deferred correction: upwind in the matrix and,
explicitly from the step's start, the difference to the face value a scheme
wants: linear upwind's [KhoslaRubin1974](@cite) from the upwind cell's limited
gradient, a WENO's along the box's lines or CWENOZ's mean over the face.

A multidimensional limiter bounds linear upwind's gradient as
[Reconstruction](reconstruction.md) bounds a gradient, at the cell's vertices
or its faces' centroids, its range the cell's, its wide neighbours' holding a
state of their own and, beside a condition, the value at each of its faces to
the condition:

```math
u_{\max} = \max\Bigl(u_c,\ \max_n u_n,\ \max_f \tfrac12\bigl(u_c + u_{g(f)}\bigr)\Bigr),
```

and ``u_{\min}`` likewise, ``n`` over the wide neighbours and ``f`` over the
cell's faces to a condition, ``g(f)`` the face's ghost. The mean is the value
the condition's relation states at the face: an inflow's, a wall's, or under a
zero gradient the cell's own. The ghost's own value lies past the face, where
an inflow's scalar, ``2 Z_{in} - Z_c``, leaves the scalar's bounds wherever the
cell differs from the inflow; the face's value does not. A cut cell's range is
its cells'.

Under a 1D limiter whose ratio is the upwind cell's gradient, linear upwind's
face value is the one [Reconstruction](reconstruction.md) forms, from the cell
``U`` upwind of the face's flux, the cell ``D`` across the face and ``U``'s
gradient ``G_U``:

```math
\phi_f = \phi_U + \frac{2\,\psi(r)}{1 + r}\, G_U \cdot (x_f - x_U), \qquad
r = \frac{2\, d \cdot G_U}{\phi_D - \phi_U} - 1,
```

``d`` the vector from ``U``'s value location to ``D``'s, and the deferred
correction is ``\phi_f - \phi_U``, taken and extrapolated as every explicit part
is. A linear field has ``r = 1`` and is exact at every face of every mesh.
Across a condition's face ``D`` is the condition's ghost, holding the value its
relation states at the cell's mirror image, and a cell beside a condition, but
a cut cell, fits its least-squares gradient with those ghosts among its
samples. Fitted to the cells with a state of their own alone, a wall cell's
gradient along the wall's normal is its difference to the cell across from the
wall, so the ratio toward that cell is one whatever the flow: on a ``24^2``
cavity every such face had ``r = 1`` exactly, and a dye left its bounds by a
fifth within 60 steps. Refitted, a zero gradient's ghost gives ``r = 0`` there,
as a ghost cell does on a line, and the dye stays within its bounds. A cut
cell's wall face has its ghost at the cell's value location, ``d = 0``, so an
outflow through a body would take the upwind value; a wall carries none.
The ratio's ``2\, d \cdot G_U`` stands for the difference behind ``U``, which
the face neighbours' least-squares gradient, the central difference on a line,
gives, and which the ratio reads by default whatever the space's `gradient`;
the wide stencil's smoothed gradient does not, and a dye under it, stated as
`UpwindGradient(gradient = LeastSquares(WideNeighbours()))`, left its bounds by
2% to 6% where under the face neighbours' it stayed within them to the solves'
tolerance under minmod's and van Albada's limiters.

Central convection is the exception: its face value, the two cells' mean, is in
the matrix, each face's coefficient the diffusive weight less
``\rho\phi_{out}/2``, and it has no explicit part. With a flux free of
divergence its convective term moves no kinetic energy. Its rows are not
M-matrix rows where a face's cell Péclet number exceeds two, and the time term
keeps them diagonally dominant only while the cell's faces' Courant number
stays below ``a_0``, 1.5 under BDF2 and 1 under backward Euler.

Written as a deferred correction, upwind in the matrix and the difference to
the mean explicit, central convection fed short waves under BDF2. For one
Fourier mode with upwinding's damping ``a`` and central convection's frequency
``\omega``, the amplification of BDF2 with ``a`` taken back from the
extrapolated levels, ``(1 + w)\,x^n - w\,x^{n-1}``, exceeds one for every
oscillatory mode at small ``a\Delta t``: a wave of four cells at a cell Courant
number of 0.5 grew 5.4% a step, and at 0.25 1.2%, where the mean in the matrix
damps it by 1.0% and 0.08%, backward Euler's form of the correction by 5.1% and
1.9%. A turbulent channel run so held three to five times the measured
cross-stream fluctuations in its core, more as the mesh was refined; taken from
the step's start instead, the correction damped enough to bring a channel
without a model back to laminar flow.

The pressure equation is a Laplacian with a coefficient per face, integrated
over the cell and so symmetric on its interior rows. Where no condition fixes
the level, it pins the owned fluid cell of lowest identity, the same cell on any
rank count.

## A PISO step

Issa's PISO [Issa1986](@cite) takes an implicit step:

1. **The momentum predictor**: each velocity component solved with the start's
   pressure gradient, ``A u^* = H - \nabla p^n``.
2. **`correctors` corrections**, each forming from the predicted velocity
   ``HbyA = A_D^{-1} H(u)`` and its face flux, with Choi's transient correction
   [Choi1999](@cite), then solving
   ```math
   \sum_f (r_{AU})_f\, A_f\, \frac{\partial p}{\partial n}\Big|_f = \sum_f \phi^{HbyA}_f,
   ```
   and correcting the face flux with that equation's own weights,
   ``\phi_f = \phi^{HbyA}_f - (r_{AU})_f A_f\, \partial_n p``, so continuity holds
   to the solve's tolerance, and the cell velocity with the pressure gradient,
   ``u = HbyA - r_{AU} \nabla p``.

``r_{AU}`` is the inverse of the momentum row's diagonal with its ghosts
eliminated, a condition face's coefficient times its ghost's weight on the cell
taken off the diagonal, which is what OpenFOAM's `A()` holds: with the raw
diagonal, a channel driven by its two pressures grew a transverse velocity
beside its inflow at large steps. The diagonal is the upwind row's even where
central convection puts the mean in the matrix, whose diagonal holds none of
the convection: a corrector is a Jacobi step on the momentum, which wants a
dominant diagonal, and ``HbyA = u + r_{AU}(b - M u)`` is consistent with any
``r_{AU}``. With the mean's diagonal, Choi's coefficient ``r_{AU}\,\sigma`` is
one in an inviscid flow, so the face flux is a second velocity never drawn back
to the cells': the inviscid Taylor-Green vortex lost 72% of its energy by
``t = 10`` at 32² and 35% at 64², against 8.5% and 1.2% with the upwind row's. On a cut mesh the face coefficient is
``r_{AU}`` interpolated by the cells' box centroids: a film of fluid against the
wall has its value almost on a face, and interpolated there its tiny
``r_{AU}`` stood for the face, which drove its pressure thirty times out of
range.

**Non-orthogonal meshes.** Under a corrected face gradient each correction
solves the pressure ``1 + n`` times, each solve balancing the predicted flux less
the non-orthogonal correction of the pressure before it [Jasak1996](@cite); the
last pass's flux is the one corrected. With no extra pass Kovasznay's flow on a
skewed grid diverged at a CFL number of one. Or once, with a wide matrix that
holds the correction, each corrected face's share of its cells' least-squares
gradients, which solves the passes' fixed point at once.

## The cell velocity's correction

The face flux and the cell velocity are corrected separately, and how the cell
is corrected is a choice:

- **By the pressure's cell gradient**, least squares over the wide stencil
  weighted by the inverse square of distance. Unweighted, the velocity grew
  without bound in a block mesh's cells 20 to 35 times as long as wide. Its fit
  takes the faces where a condition states the pressure, at their centroids,
  as OpenFOAM's gradients take a patch's value: without them a cell beside an
  outflow fitted the pressure one-sided, and the backward step's last column,
  cells 22 times as long as tall, oscillated at a Courant number of 12.
- **From the faces**, the area-weighted fit of a cell vector to its faces'
  normal corrections. Where every face's correction is zero, as for a fluid at
  rest whose pressure balances a body force face by face, the cell's is zero.
- **Symmetry-preserving**, Trias et al.'s coupling [Trias2014](@cite): the cell
  correction is the transpose of the face interpolation, times the cell's own
  ``r_{AU}``, and so is the predictor's pressure gradient, so the work the
  pressure does on the cells is what it does on the faces; and the predicted flux
  takes no transient correction. The interpolation weights each cell by its own
  share of the distance to the face, which makes the transpose reproduce a
  uniform field on every mesh whose faces are orthogonal to the lines between
  their cells; elsewhere the transpose is solved with the cell's
  area-and-distance matrix. Under Choi's correction the face flux is a second
  velocity carried from step to step, and the inviscid Taylor-Green vortex lost
  ``8.5 \times 10^{-2}`` of its energy by ``t = 10`` at 32² at any step; under this
  coupling ``2.0 \times 10^{-2}``, ``1.1 \times 10^{-2}`` and ``5.9 \times 10^{-3}``
  at Courant numbers 0.5, 0.25 and 0.125. The price is Choi's: the steady answer
  depends on the step, the cavity's by ``4.4 \times 10^{-4}`` of the lid speed
  between Courant numbers 0.5 and 4.

## Time

Backward Euler is first order. BDF2 is the two-level backward difference on
steps of varying size,

```math
\frac{\partial u}{\partial t} \approx \frac{a_0 u^{n+1} - a_1 u^n + a_2 u^{n-1}}{\Delta t},
\qquad w = \frac{\Delta t}{\Delta t_{n-1}}, \quad
a_0 = \frac{1 + 2w}{1 + w}, \quad a_1 = 1 + w, \quad a_2 = \frac{w^2}{1 + w},
```

and it extrapolates to the new level what a step otherwise takes from its start,
the convecting flux and the explicit source, as ``(1 + w)\, x^n - w\, x^{n-1}``:
lagging the flux left it first order, lagging the source 1.6. A step with no level
behind it is backward Euler's: the first, one after a regrid, and one more than
``1 + \sqrt2`` times the step before, beyond which the difference is not
zero-stable. On a translating Taylor-Green vortex its time error falls as 1.94
and 2.07 against 0.87 and 0.95 for backward Euler. A standing vortex is no
test: it changes so slowly that the spatial error's drift with the step is
larger than the time error.

**The step** is the Courant condition, its measure the space's choice. The
isotropic measure, the default, is a cell's narrowest width over the fastest
speed it or a face neighbour holds, ghosts included, so a moving lid sets a
cavity's first step. The faces' measure is the compressible step's, the cell's
faces' sum of the normal speed,

```math
\Delta t_c = \frac{2 V_c}{\sum_f A_f s_f}, \qquad s_f = \max\bigl(|u_c\cdot n_f|, |u_n\cdot n_f|\bigr),
```

``n`` the neighbour across ``f``, which a flow along an axis of a box takes
alike. On cells thin across a flow and long along it, a channel's or a boundary
layer's, it is the time the flow takes to cross the cell the way it does: on a
channel at ``Re_\tau = 180`` graded to a first cell of one wall unit, five to
nine times the isotropic step on the same state, 7.4 without a model. A lid's
motion is along its own face, so under it a cavity from rest takes the largest
step allowed.

## Scalars and buoyancy

Each scalar is solved after the corrections, convected by the step's final flux
with its own operator, ``\gamma = \rho\kappa``. The advective form keeps a scalar
within its bounds whatever the flux's divergence, the conservative form its
total to round-off.

Boussinesq buoyancy makes one scalar a temperature: the density is constant but
in the body force ``\rho(1 - \beta(T - T_0))\,g``, whose constant part the pressure
takes up, leaving ``\rho b g``, ``b = -\beta(T - T_0)``. It is split as

```math
\rho b g = \nabla\bigl(\rho b\, (g\cdot x)\bigr) - \rho\, (g\cdot x)\, \nabla b,
```

the pressure column holding ``p_{rgh} = p - \rho b\,(g\cdot x)`` and the rest a face
flux, the normal derivative of ``b`` formed as the pressure's is times the mean of
the two cells' ``g \cdot x``. Around any loop of faces a stratification along ``g``
telescopes, so the pressure balances it face by face on any mesh, and the cell
velocity keeps the balance only if it takes its correction from the faces.
Measured: a stratified fluid at rest stays at rest to ``1.1 \times 10^{-12}`` on a
box, its free-fall speed 266; a force on the cells, tried first, moved it at
0.38 beside the walls, the one-sided gradient there not exact for the quadratic
hydrostatic pressure.

## A body force

A uniform force ``f`` per unit volume enters where the cell velocity's
correction reads it. Under the cell gradient it is in the momentum equation's
explicit part, so ``HbyA`` holds ``r_{AU} f`` and the face flux it predicts the
force's share; the pressure ``f \cdot x`` then balances it face by face and
``u = HbyA - r_{AU} \nabla p`` is zero. Under a correction from the faces it is
a face flux, ``A_f f \cdot n_f``, beside a buoyancy model's: in the cell's own
balance a wall's face, whose flux is imposed, would otherwise stand for no
force while its neighbours do, and a fluid at rest under the force moved there
by ``10^{-2}`` in twenty steps. Measured: a fluid at rest in a closed box under
the force stays at rest to ``10^{-12}`` under either correction; plane
Poiseuille flow driven by it between periodic ends converges to its parabola
at second order on the box and on a periodic tree refined by the walls.

## A convective outlet

`PressureOutlet` copies the velocity and the scalars from the cell beside it, a
zero gradient that a wave crossing the plane does not have. `ConvectiveOutlet`
carries each of them out at a convective speed ``U_c`` [Orlanski1976](@cite),

```math
\frac{\partial \phi}{\partial t} + U_c \frac{\partial \phi}{\partial n} = 0,
```

at each face, in the step's own time derivative, with the face's value
``\phi_f = (\phi_c + \phi_g)/2`` and the normal derivative
``(\phi_g - \phi_c)/h``, ``h`` the distance from the cell to its ghost. With the
time derivative's weights ``a_0`` of the new level and ``a_2`` of the level
before the step's start (``1`` and ``0`` under backward Euler), the ghost is

```math
\phi_g = \phi_c - q\,(\phi_c - \phi_f^0) + p\,(\phi_f^0 - \phi_f^{00}),
\qquad q = \frac{a_0}{\alpha + a_0/2}, \quad p = \frac{a_2}{\alpha + a_0/2},
\quad \alpha = \frac{U_c \Delta t}{h},
```

a relation of the cell whose coefficient changes with the step. ``U_c`` is the
stated speed, as most incompressible simulations take a bulk velocity
[SaniGresho1994](@cite), or each face's outflow speed from the step's
convecting flux, no less than zero, which is pointwise and so the same on any
rank count. The operators' ghost rows are a zero gradient's, which a step does
not change and the multigrid's elimination reads once, and the rest of the
relation is the cell's row: ``q`` times the face's coefficient on the diagonal,
and the constant on the explicit source. The faces' values at the new level
follow from the solved cell, ``\phi_f = \phi_c + (q(\phi_f^0 - \phi_c) +
p(\phi_f^0 - \phi_f^{00}))/2``, and are the scheme's state: in its cache between
steps, in a restart file as face arrays, a boundary face keyed by its inside
cell, and taken from the cells beside the outlet at the first step and after a
regrid, as BDF2's previous level is, so a regridding run continued from a file
written just after a regrid is the uninterrupted run bit for bit. A ghost's
explicit fill stays the zero gradient; what reads the outlet's ghost within a
step is the operator.

The share ``q`` is the face's time derivative, which a steady flow has none
of. PISO's coupling, ``r_{AU}``, is the inverse of the row's diagonal with its
ghosts eliminated, and it leaves the share out: with it, a channel marched to
rest settled ``1.4 \times 10^{-5}`` from `PressureOutlet`'s answer at a Courant
number of 1 and ``6 \times 10^{-6}`` at 4, on every mesh from 24 by 12 cells to
96 by 48, since the steady face flux reads ``r_{AU}``; without it the answers
agree to round-off whatever the step, the pressure held at the outlet.

**The pressure is free unless stated.** A held pressure flattens a vortex's
pressure deficit where it crosses the plane, and the elliptic pressure carries
that upstream by about the vortex's size. Left free, the pressure has a zero
normal gradient at the outlet, so the pressure equation corrects nothing across
its faces and their flux is imposed: each face's convected velocity at the new
level, ``\phi_f`` for the velocity, through the face. Where no other condition
fixes the pressure's level, the equation pins its reference cell, and the
outflow is scaled so that it balances what every other condition's faces let
in, as OpenFOAM's `adjustPhi` scales it; the pinned cell then has nothing to
absorb, and continuity holds to round-off in every cell. The balance is a sum
over faces on several ranks, so it is taken in the order of the faces' keys,
those the restart file names them by, after gathering every rank's, and a
decomposed run is serial's bit for bit.

Measured on a Lamb-Oseen vortex of core radius 0.1, its swirl peaking at 0.3,
carried by a unit stream from 0.5 through a box 1 long and periodic across,
under BDF2 at a Courant number of 0.5 on 64 cells a unit, against the same
vortex in a box four times as long: the rms velocity difference over the short
box, over the swirl's peak, as the vortex's centre reaches 0.8, the plane and
1.1, and once it has gone, at 1.6.

| convection | outlet | 0.8 | 1.0 | 1.1 | 1.6 |
|---|---|---|---|---|---|
| central | `PressureOutlet` | 6.0e-3 | 3.0e-2 | 3.7e-2 | 5.6e-3 |
| | held | 5.9e-3 | 3.0e-2 | 3.7e-2 | 4.2e-3 |
| | free | 1.4e-3 | 4.5e-3 | 7.0e-3 | 1.1e-3 |
| linear upwind, unlimited | `PressureOutlet` | 5.8e-3 | 3.0e-2 | 3.5e-2 | 4.0e-3 |
| | free | 9.1e-4 | 7.9e-3 | 3.9e-3 | 1.1e-3 |
| linear upwind, Barth and Jespersen | `PressureOutlet` | 5.7e-3 | 3.0e-2 | 3.5e-2 | 4.0e-3 |
| | held | 5.7e-3 | 3.0e-2 | 3.5e-2 | 4.0e-3 |
| | free | 8.6e-3 | 1.3e-2 | 7.1e-3 | 2.2e-3 |

Held, the convective outlet is `PressureOutlet`'s while the vortex crosses:
what flattens it is the pressure. Free, the difference as it crosses is a
ninth to a quarter of `PressureOutlet`'s under central convection and
unlimited linear upwind, and a fifth to two fifths under Barth and Jespersen's
limiter; once it has gone, a fifth to a half. The limiter at the outlet's
cells, whose gradients are one-sided, costs the free outlet the vortex's
approach, where it is half as far again from the long box as `PressureOutlet`;
unlimited it is nearer at every time. From 32 cells a unit to 64,
`PressureOutlet`'s difference as the vortex crosses changes by at most a
sixth, a property of the held pressure rather than of the mesh, and the free
outlet's falls by up to two fifths. A stated speed of 1 changed little: each
face's own speed was as near or nearer under central convection.

**Backflow.** A convective speed pointing into the domain would carry in what
lies outside it, which is not known, so each face's own speed is floored at
zero, where the relation holds the face's previous value. A free outlet's face
whose speed is zero, the flow entering or at rest, takes its flux from the cell
beside it, as a zero gradient does, so it follows the flow inside; and where
nothing leaves through the outlet at all, as from rest, the balance spreads the
inflow over its faces by area instead of scaling. Without either, a channel
started from rest let nothing out, the pinned cell absorbing the inflow, and a
band of fluid entering through half the outlet kept entering for good while the
stream jetted through the rest at three times its speed.

Measured on the shedding cylinder at Re 100, on the twelve blocks at D/16 with
the downstream blocks cut short. With the outlet 5 diameters past the body's
centre no outlet admits backflow, the cells beside it no slower than 0.15; in
the near wake, at 2.5 and 3.5, a held pressure, `PressureOutlet`'s or the
convective outlet's, takes fluid in through up to a fifth of the outlet's faces
in nine steps of ten and stops the wake shedding, its lift's amplitude 0.00 to
0.02, where the free outlet's faces, carried at their own speed, slow to zero
and take none, and the wake sheds, the lift's amplitude 0.375 and 0.286 and the
Strouhal number 0.128 and 0.142 against the long box's 0.164. Every run was
bounded and a passive scalar within its bounds, so the energy-stable outflow
term of [DongKarniadakisChryssostomidis2014](@cite) is not built.

What it pays, on the same cylinder at D/16 on the twelve blocks, their
downstream blocks ending 16, 8 or 4 diameters past the body instead of 32:
at 8 the convective outlet holds the Strouhal number, the mean drag and the
lift's amplitude within 0.7% of the whole box's on 37% fewer cells, where
`PressureOutlet` is 1.6% and 1.7% low in the first two; at 16 both are within
1.3%; at 4 neither holds, `PressureOutlet` 7% to 9% off and the convective
outlet 5% to 6% low in all three
(`cylinder_incompressible_2D.jl`).

Measured on a plane wave of the transverse velocity and of a dye, a Gaussian
of width 0.1 carried at unit speed through a box periodic across, against the
same wave in a box twice as long, at a viscosity and diffusivity of
``10^{-3}``. Under central convection, whose face value reads the ghost, the
largest rms reflection while the wave crosses is a thirtieth to a fiftieth of
`PressureOutlet`'s and falls at second order with the mesh at a Courant number
of 0.5, the order of the face's own difference:

| cells across a unit | `PressureOutlet`, BE | `ConvectiveOutlet`, BE | `PressureOutlet`, BDF2 | `ConvectiveOutlet`, BDF2 |
|---|---|---|---|---|
| 32  | 1.67e-2 | 9.29e-4 | 3.14e-2 | 2.52e-3 |
| 64  | 7.04e-3 | 1.88e-4 | 9.70e-3 | 3.11e-4 |
| 128 | 2.11e-3 | 4.25e-5 | 2.43e-3 | 5.62e-5 |
| 256 | 4.55e-4 | 9.18e-6 | 4.92e-4 | 1.07e-5 |

On one mesh the step hardly moves it: it converges to the reflection of the
semi-discrete relation, at second order in the step under BDF2 (1.99, 2.04,
2.02 from a Courant number of 0.8 to 0.05) and at first under backward Euler
once the step is small (0.85, 0.92, 0.96 from 0.1 to 0.006). Under upwind
convection an outflow face's value is the cell's whichever the outlet, and only
the diffusive term reads the ghost: the convective outlet's reflection is a
tenth of `PressureOutlet`'s at 64 cells and a twentieth at 256, where
`PressureOutlet`'s, a zero gradient held against the wave's, does not fall with
the mesh. A uniform stream is kept exactly, under a Krylov momentum solve.

## Subgrid models

A subgrid model's eddy viscosity ``\nu_t`` makes the stress
``(\mu + \rho\nu_t)(\nabla u + \nabla u^T)``, the models and their filter widths
the compressible flow's ([Subgrid models](subgrid.md)); its isotropic part is
the pressure's. Its divergence is split as

```math
\nabla\cdot\bigl((\mu + \rho\nu_t)\nabla u\bigr) + \nabla\cdot\bigl(\rho\nu_t (\nabla u)^T\bigr),
```

the first the operator's diffusive term with a coefficient per face,
``\mu + \rho\nu_t`` there, and the second explicit, in the step's source beside
the deferred corrections. The molecular viscosity's transposed part,
``\mu \nabla(\nabla\cdot u)``, vanishes for a velocity free of divergence and is
left out, so a model with a zero constant is the run without one bit for bit.
A face's coefficient stays positive, so every interior row is still an M-matrix
row dominant by exactly ``\sigma``, and ``r_{AU}``, the pressure equation and the
multigrid read it as they read a constant one.

The eddy viscosity is evaluated once a step, from the step's start, as the
explicit source is: the velocity's cell gradient, the corrected face
gradient's own where there is one, wherever a face reads it, each cell's
``\rho\nu_t``, and each face the mean of its two cells', zero at a no-slip wall,
whose shear is resolved. The gradient is read on both sides of a face, which the
halo counts. Under BDF2 it is extrapolated to the new level with the rest,
``(1 + w)\,\mu_t^n - w\,\mu_t^{n-1}``, and held no lower than zero; the previous
level's is in a restart file. A scalar's diffusivity is
``\rho\kappa + \rho\nu_t / Sc_t``, a buoyancy model's temperature's over
``Pr_t``.

**The k-equation.** `KEquation()`'s subgrid energy is a scalar after the
passive ones, solved with them by its own convection-diffusion operator, its
diffusivity ``\mu + \rho\nu_t/\sigma_k`` per face. Its production,
``2\mu_t\, S^d\!:\!S^d``, is explicit, in the scalar's explicit part from the step's
start and extrapolated under BDF2 with it; its dissipation is linearised on the
operator's diagonal, a sink per cell beside the time term,
``\rho\, C_e\sqrt{k^*}/\Delta``, ``k^*`` the energy extrapolated to the new level and
no lower than zero, so the row stays an M-matrix row and the energy stays
non-negative wherever the explicit part does; the floor holds it there after
the solve. A no-slip wall holds it at zero, its ghost the cell's negated, and a
`VelocityInlet` states it as `K`. Its isotropic stress is in the pressure,
which then holds ``p + \tfrac23\rho k``, and so is the production's share of it,
``-\tfrac23 k\,\nabla\cdot u``, which vanishes.

| Case | Result |
|---|---|
| Couette flow through a stated viscosity ``\mu + a\cos 2\pi x \cos 2\pi y``, exact with the pressure ``-a \sin 2\pi x \sin 2\pi y`` | second order on the box, a tree refined along the flow and a skewed grid (the velocity's mean error at 3.1, 1.8 and 1.9 from 16 to 32 cells); without the transposed part it does not converge, its error ``9 \times 10^{-3}`` on the box and the tree and ``4 \times 10^{-3}`` on the skewed grid at every spacing |
| the same with no variation | exact to round-off on the box and the tree |
| the translating Taylor-Green vortex under Smagorinsky's model, ``\nu_t`` up to 1.9 times ``\nu`` | BDF2 second order in time, 1.98 and 1.99, and 2.00 on steps alternating about the base; with the eddy viscosity lagged 1.94 and 1.91, and 1.98 and 1.80, falling toward first order |
| the cavity on a refined tree of 2324 cells, Smagorinsky's model at ``C_s = 0.5``, ``\mu_t`` up to 1.8 times ``\mu`` | every interior row an M-matrix row; the multigrid 3 iterations a momentum solve, as without the model |
| the Taylor-Green vortex at Re 1600, `Central` convection and the symmetry-preserving coupling | on ``32^3`` WALE and the dynamic model hardly act on the laminar vortex and follow the run without a model, 18% below the spectral dissipation rate at ``t = 9``, the other three acting on it and peaking at ``t = 6.2`` to 6.5; on ``64^3`` every model lowers the rate at ``t = 9`` below the run's without one, 23% low, the dynamic model least, its peak the nearest, 0.0106 at 8.2 against 0.0127 near 9; no run reaches the spectral peak |
| the k-equation in a homogeneous shear, ``\gamma = 2``, ``\Delta = 1/32``, to ``t = 4`` | the ordinary differential equation's solution at first order in time under backward Euler (``3.5 \times 10^{-3}``, ``1.8 \times 10^{-3}``, ``8.8 \times 10^{-4}`` at Courant numbers 0.5, 0.25, 0.125) and at second under BDF2 (``3.7 \times 10^{-5}``, ``9.3 \times 10^{-6}``, ``2.4 \times 10^{-6}``) |
| the k-equation's decay from rest | first order under backward Euler, 1.01 and 1.00, and second under BDF2, 2.40 and 2.19, against ``k_0/(1 + t/\tau)^2`` |
| threads, ranks, a restart, a device | bit for bit with Jacobi at 2 to 4 ranks on the box, a refined tree and a skewed grid, and with the default solvers within ``1.4 \times 10^{-10}`` at 4 ranks; a BDF2 continuation's file the uninterrupted run's byte for byte, serially and on three ranks; admissible and widening nothing in `Float32` |

## What was measured

A uniform stream on a periodic box is exactly unchanged; the flux's divergence
is at round-off of the largest face flux; a checkerboard pressure is gone in one
step. Taylor and Green's vortex is first order with upwind convection and second
with linear upwind; plane Poiseuille flow second order on all three meshes;
Kovasznay's flow at Re 40 second order on the box, a refined tree and a skewed
unstructured grid, where only the corrected face gradient converges; the
lid-driven cavity second order against Botella and Peyret, its steady answer
independent of the step but in the singular corner cells. Under van Leer's
limiter from the upwind cell's gradient, the face neighbours', Kovasznay's flow
stays second order on all three, its error 1.02 to 1.14 times Barth and
Jespersen's limited gradient's, and the cavity at ``128^2`` and Re 1000 is
0.0069 and 0.0076 from Botella and Peyret in ``u`` and ``v``, the unlimited
gradient's 0.0065 and 0.0076 and Barth and Jespersen's 0.0068 and 0.0079.
Their range holding each condition face's value lowered Barth and Jespersen's
error on the cavity at ``64^2`` and Re 1000 from 0.0366 and 0.0535 to 0.0286
and 0.0353, and Kovasznay's at 24 and 48 cells by 12% to 16% on the box and
6% to 9% on the skewed grid, about as before on the refined tree.
Bounded at the faces' centroids, `points = FaceCentroids()`, or direction by
direction, `MultiDirectional`, the gradient lowers Kovasznay's error on the
24-cell box by 10% and 15% against the vertices, and lets a dye in the cavity
out of its bounds by up to 1e-3 at a Courant number of one and 5e-4 at 0.5,
where one factor at the vertices keeps it within them to the solves'
tolerance.
