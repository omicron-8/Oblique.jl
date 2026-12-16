# Boundary conditions

```@meta
CurrentModule = Oblique
```

## Ghost cells

Every boundary face has a ghost cell beyond it, which its condition fills, so
the face flux and the gradients are taken as at an interior face. A condition
is stated in one of two ways.

**As a relation**, linear in the interior: ``U_g = \sum_j a_j U_{s_j} + b``, of
which the usual two-point spelling is ``U_g = a U_c + b``. `Zerograd` is
``a = 1, b = 0``; `FixedValue(T)` mirrors the cell about the face,
``U_g = 2T - U_c``; `FixedFlux` adds the flux over the conductivity,
``T_g = T_c + \dot q\, \Delta x/\lambda``; `HeatTranCoef` blends toward the
surroundings, ``T_g = T_c + Bi\,(T_\infty - T_c)``, ``Bi = h\Delta x/\lambda``, so
that the face's conduction equals the convective transfer. ``\Delta x`` is the
boundary-normal spacing of the cell, twice its centroid's distance from the
face on an unstructured mesh. One statement serves three uses: the explicit
ghost value, the ghost's row in an assembled matrix and the same row for a
matrix-free apply, so an explicit and an implicit run see one condition. A
periodic ghost states the relation to the image cell it copies.

**As a ghost state**, for a nonlinear condition: the ghost's state given the
interior's, in the boundary's frame, its first axis the inward normal. The
compressible openings are stated so. Under `FaceBoundary` the condition answers
at its face too, to the state extrapolated there, so the waves entering are
imposed on the face's reconstructed state.

A condition that imposes its face flux, a slip wall's pressure, overwrites its
faces' fluxes in a second pass after the face loop.

## Characteristics

At a plane with inward normal velocity ``u`` and sound speed ``c``, the waves
crossing it travel at ``u - c``, ``u``, carrying entropy, the tangential
velocity and every scalar, and ``u + c``. A boundary may impose one quantity
per wave entering: imposing more makes it reflect, imposing less leaves the
problem underdetermined. So `Pressure`, the general opening, reads the sign of
``u`` at each face every step:

| branch | test | imposed |
|---|---|---|
| supersonic outflow | ``u + c < 0`` | nothing |
| subsonic outflow | ``u < 0`` | ``p`` |
| subsonic inflow | ``u - c < 0`` | ``\rho, p, v_t, Y, Z``, not ``u`` |
| supersonic inflow | otherwise | everything |

`Inlet` and `Outlet` are its two ends, the branch fixed in advance. Tangential
velocity is imposed where its shear wave enters and taken from the inside where
it leaves, and it is in the ghost's total energy either way: at Mach 2.5 along a
face, leaving it out gave a pressure of ``-75`` kPa on the first step.

**A subsonic outflow reads the wave that leaves**, at ``u - c``, whose invariant
``u - p/(\rho c)`` gives

```math
u_g = u + \frac{p_{back} - p}{\rho c}.
```

The opposite sign is stable but wrong: asked to hold 120 kPa at the end of a
subsonic duct, it settled the interior at 9.4 kPa; with the sign right the same
case averages 121.7 kPa, the 1.5% the undamped organ-pipe mode of an inviscid
duct between two reflecting planes.

**So does a subsonic inflow**: `Pressure` and `TotalPressure` take from the
state they are given only the leaving wave's Riemann invariant,
``u - 2c/(\gamma - 1)``, `TotalPressure` at the sound speed its reservoir's total
enthalpy allows, the larger root of a quadratic. The invariant's acoustic
linearisation, ``p - \rho c u``, asked a 10 bar reservoir opening onto gas at
1 bar for an inflow at 1.8 times the sound speed, where the invariant gives the
reservoir at rest, the shock tube that opens.

**A thermally perfect gas states its own isentrope.** At a fixed composition
its entropy is ``\phi(T) - R \ln p``, ``\phi`` the species' standard entropies
weighted, so a reservoir at ``(p_0, T_0)`` reaching a speed ``V`` has the
temperature of the enthalpy ``h(T_0) - V^2/2`` and the pressure
``p_0 \exp((\phi(T) - \phi(T_0))/R)``. Its Riemann invariant is

```math
u - G(T), \qquad G(T_b) - G(T_a) = \int_{T_a}^{T_b} \frac{c_p}{c}\, dT
= \int_{\sqrt{T_a}}^{\sqrt{T_b}} 2 \sqrt{\frac{c_p c_v}{R}}\, ds,
```

``c^2 = c_p R T / c_v`` a function of the temperature alone, ``2c/(\gamma - 1)``
for a constant ratio. The integral is taken by Gauss and Legendre's rule on
each interval of the fits, in ``s = \sqrt T``, where the integrand is smooth, to
round-off. `TotalPressure`'s inflow speed solves
``h(T_b) + (u_b^2 + u_t^2)/2 = h(T_0)`` with ``u_b = u + G(T_b) - G(T)`` by Newton's
method from the reservoir's temperature. A nozzle of hot air from 3000 K then
converges at second order on the exact flow along the isentrope, whose exit
pressure a ratio frozen at the reservoir's temperature puts 4.7% off.

**Every branch that changes the density rewrites the scalar rows.** A ghost's
``\rho Y`` is its density times its composition; keeping the interior's would
make the ghost's composition ``\rho_{old}/\rho_{new}`` times the cell's. Every
ghost is built from ``(\rho, u, p, Y, Z)``, which guarantees it.

**An inflow states each scalar's whole flux** [Danckwerts1953](@cite). At a
face the flow enters, of mass flux ``\dot m``, the face's flux of each
composition scalar and passive scalar becomes the stream's,

```math
F_{\rho Y_k} = \dot m\, Y_k^{in}, \qquad
F_{\rho E} \mathrel{+}= \sum_k h_k(T_f) \left(\dot m\, Y_k^{in} - F^{\circ}_{\rho Y_k}\right),
```

``F^{\circ}`` the sum of the inviscid and transport fluxes the face formed and
``T_f`` the mean of the cell's and the ghost's temperatures: the energy takes
each species' enthalpy times what its flux gained, as a diffusion flux carries
it. It is written after the transport term (`statedScalarFlux!`). Under an
upwind flux on the finite volumes the inviscid flux already carries the stated
composition and this removes the face's diffusion; on the finite-difference
space the face beside a condition takes KEEP's two-point flux, whose
convective part carries the mean of the cell's and the stated composition, and
this replaces it too. The cell beside the inlet then holds the tail its
diffusion and the stream balance, as at Cantera's inlet, where
``\dot m Y_k^{in} = \dot m Y_k(0) + j_k``. Holding the values at the faces
instead (`StatedValues()`) lets the tail diffuse out: Smooke's rich methane
flame on 40 um with its inlet 2 mm upstream held 0.68% less hydrogen in its
burnt gas than its stream and burnt 0.90% faster than with its inlet 6 mm
upstream; under the stated flux 0.04% more and 0.02% slower, and at 6 mm the
two statements agree to 2e-6.

## Non-reflecting openings

Poinsot and Lele [PoinsotLele1992](@cite) state an entering wave's amplitude
rather than a value. At an outflow, in the boundary's frame, the acoustic wave
``w_5 = p + \rho c u`` enters at ``\lambda = u + c``:

```math
\frac{\partial w_5}{\partial t} + \mathcal L_5 + \mathcal T_5 = 0, \qquad
\mathcal L_5 = \lambda \frac{\partial w_5}{\partial n} = K (p - p_\infty), \qquad
K = \sigma (1 - M^2) \frac{c}{\ell},
```

``\ell`` the domain's length along the flow. Stating ``\mathcal L_5`` states the
normal derivative of ``w_5`` at the boundary, which a ghost a distance ``h``
outside holds as ``w_{5,g} = w_{5,c} - h \mathcal L_5/\lambda``, half the distance
at the face under `FaceBoundary`. Nothing in it is a time derivative, so the
condition needs no step and keeps no state: the scheme's update of the cell
integrates it. Written as a step of ``f = hK/(2\lambda)`` from the wave that
reflects nothing toward the one that holds ``p_\infty`` exactly, `Outlet`'s, ``f``
is held to one, so a large ``\sigma`` on a coarse mesh gives `Outlet` and never a
ghost past it. The leaving wave is the real side's at the face; the entering
one is the cell's, since taken from the extrapolated face state it grew 686
times in 20 acoustic times.

In a closed tube the mean pressure above the target obeys
``(\ell/c)\,q'' + q' + Kq = 0``, its slow root about ``\sigma c/\ell``; the
measured decay agrees within 1%. A pulse leaves a hundredth of itself behind at
``\sigma = 0.25``, two ten-thousandths at ``\sigma = 0``, against nine tenths
from `Outlet`.

**The transverse terms**, with ``v_t`` the tangential velocity in the boundary's
frame,

```math
\mathcal T_5 = v_t \cdot \nabla_t p + \rho c^2\, \nabla_t \cdot v_t + \rho c\, v_t \cdot \nabla_t u,
```

checked on the isentropic vortex, whose every derivative is known, to
``5 \times 10^{-8}``. Poinsot and Lele's LODI drops them from the entering wave,
``\beta = 1``, and reflects what they carry in: as a vortex crosses they are as
large as ``\mathcal L_5``. Keeping them whole leaves the mean pressure unheld. Yoo
and Im [YooIm2007](@cite), as Lodato, Domingo and Vervisch, keep a share
``1 - \beta``, ``\beta`` the normal Mach number, which on the exact vortex leaves
the amplitude within a tenth of the exact one. The gradients are least squares
over the wide stencil, weighted by inverse distance, over the cells holding a
state of their own.

The inlet relaxes its entering waves alike, the acoustic one toward the target
normal velocity at ``hK/(u + c)``, and the entropy, shear and scalar waves,
which travel at ``u``, toward the target temperature's density at the face's
pressure, the tangential velocity and the scalars, at ``hK/u``.

## Walls

**A slip wall** imposes the face flux of a wall, its pressure alone, so no mass
crosses it exactly; its ghost is a zero-gradient copy, there so the flux has a
face state to read. Under a transport model it states the flux a free-slip,
adiabatic wall carries: the normal stress
``2\mu\, \partial u_n/\partial n + \lambda \nabla\cdot u``, with
``\partial u_n/\partial n`` taken to the cell's mirror image, and no shear, heat
or work. Read through its copied ghost, the face carried the cell's normal
velocity to the wall, and a closed box of slip walls holding a vortex lost
energy at a rate halving with the spacing; it now keeps it to round-off.

**A no-slip wall** mirrors the velocity about the wall's,
``u_g = 2u_w - u``, keeps the pressure, and holds the cell's temperature
(adiabatic) or ``2T_w - T`` at no less than ``T_w/2`` (isothermal): beside 2800 K
gas at a 300 K wall the mirror went negative. Its inviscid flux is a slip
wall's.

### A wall that conducts

A `ConjugateWall` stands for a solid of thickness ``t`` and conductivity
``k_s`` beyond the wall, whose far side is held at a temperature or gives its
heat to a far field through a coefficient ``h``: a resistance ``R = t/k_s``,
plus ``1/h`` toward a far field, between the wall and the reference ``T_r``,
the far side's temperature or the far field's. The solid stores no heat, so the
heat the fluid conducts to the wall across the distance ``d`` from the cell's
centroid is the heat the solid passes on:

```math
k_f\,\frac{T_c - T_w}{d} = \frac{T_w - T_r}{R}, \qquad
T_w = \frac{T_r + \psi\,T_c}{1 + \psi}, \qquad \psi = \frac{k_f R}{d},
```

and the ghost mirrors the cell about ``T_w``, ``T_g = 2T_w - T_c``, as at a wall
held at it. With no resistance ``T_w`` is ``T_r``, the held wall bit for bit.
Where ``k_f`` is constant, in heat conduction and for an incompressible flow's
Boussinesq temperature, whose conductivity is ``\rho c_p \alpha``, the relation
is linear with each face's own weights,

```math
T_g = \frac{\psi - 1}{\psi + 1}\,T_c + \frac{2T_r}{1 + \psi},
```

and an implicit solve's row is the Robin condition exactly. A gas's
conductivity varies with its temperature, and the face takes it at the mean of
the cell's and the ghost's, the wall's: so ``k_f`` is taken at ``T_w``, and
``T_w = g(T_w)``, ``g`` the balance at ``k_f(T_w)``. Its slope,
``(k_f'/k_f)(T_w - T_r)(T_c - T_w)/(T_c - T_r)``, is small for a gas, so passes
``T \leftarrow g(T)`` converge, but slowly, up to 25 of them to rounding;
secant steps on the residual ``g(T) - T``, from the cell's temperature and a
first pass, take three to seven.

Compressible flow forms each ghost from its stage's state. Low-Mach flow
conducts enthalpy, ``\alpha\,(h_c - h_w)/d``, so its balance takes the
conductivity as the diffusivity at ``T_w`` times the mean heat capacity
between the cell and the wall, ``(h_c - h(T_w))/(T_c - T_w)``: a mixture's heat
capacity varies, and its own at ``T_w`` would not balance the heat the fluid
conducts. Its enthalpy keeps a mirror's weight in its matrix and takes the
wall's enthalpy ``2h(T_w, Y_c)`` again each step from the current state, a
solve behind it, which damps at any step: one cell conducting through the wall, its rate
``C``, grows by ``(1 + \Delta t\, C\,\psi/(1 + \psi))/(1 + \Delta t\, C) < 1``
a step. Under the law of the wall the heat crosses the layer, of conductance
``\Gamma``, and the solid in series, ``q = (T_r - T_h)/(1/\Gamma + R)``; under
the equilibrium layer, whose energy integrates to
``T_h = T_w - q A_1 - \tau A_2``, the solid adds ``T_w = T_r - qR``, so
``q = (T_r - T_h - \tau A_2)/(A_1 + R)``
([Wall models](wall-models.md)).

A body's walls, cut cells' and the ghost-cell wall's, are in
[Embedded boundaries](embedded.md).

**Behind a travelling shock an inflow serves better than a wall.** A wall behind
a shock must bring the gas leaving it at 468 m/s back to rest, so it launches a
rarefaction, at ``u + c = 954`` m/s, faster than the 748 m/s shock, which
overtakes and weakens it: the shock-bubble's peak pressure fell from 450 to
371 kPa. An `Inlet` at the post-shock state keeps the driven gas uniform; its
mass balance is then exact and its energy balance not, the subsonic inlet
leaving the pressure to the interior. A closed end the flow never reaches is
better than an outlet there, which reports reversed flow while the gas ahead of
the shock is at rest.
