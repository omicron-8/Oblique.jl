# The finite-difference space

```@meta
CurrentModule = Oblique
```

`PointValueFD`'s state is the point values at the cell centres, not the cell
averages, which is why it is a space of its own: a restart, an initial condition
and a total all read what `U` means. Its residual is still a conservative
difference of face fluxes along the box's lines, gathered as the finite volumes'
is, so it conserves ``\sum U V`` exactly.

## The convective terms

A central difference of order ``2L``, ``(\partial f/\partial x)_i =
\sum_{l=1}^L a_l (f_{i+l} - f_{i-l})/h``, is a conservative difference of face
fluxes,

```math
F_{i+1/2} = \sum_{l=1}^{L} a_l \sum_{m=0}^{l-1} \bigl(f_{i-m} + f_{i-m+l}\bigr).
```

Pirozzoli [Pirozzoli2010](@cite) replaces each pair ``f_a + f_b`` by
``2\tilde F(u_a, u_b)``, a symmetric two-point flux. For a split form, whose
two-point flux is a product of means, the result is the central difference of
the split form at the order of the weights, and every property the two-point
flux has between neighbours, the kinetic energy's and the pressure equilibrium's,
carries to the wide stencil. A Riemann flux is refused there: its dissipation
between cells ``l`` apart discretises nothing.

**Written as a correction.** With ``w_l = 2a_l``, ``\sum_l l\, w_l = 1``, so

```math
F = F_1 + \sum_{l \ge 2} w_l \sum_m \bigl(\tilde F_{l,m} - F_1\bigr), \qquad F_1 = \tilde F(u_L, u_R).
```

The plain sum gives a uniform state ``F_1 \sum_l l w_l``, which is ``F_1`` only to
an ulp; the correction gives it exactly, so a uniform stream is steady beside a
wall too.

**Narrowing.** A face takes the widest central stencil the box holds with cells
of a state of their own on both sides, down to ``F_1`` with the ghost at a
condition's face. Every face keeps one flux, so the scheme conserves, and the
stencil stays symmetric, so the split form's properties hold wherever the cells
are real; a one-sided closure would break them. The price is the closure's
order, two at a condition's face and the one beside it, then four, six and
eight, which bounds an open box's global order near three
[Gustafsson1975](@cite).

**At order 2** a face's flux is the space's flux of its two cells' states, taken
by the finite volumes' own first-order loops, so the space is the finite-volume
box under `CellStates()` bit for bit, under any flux, and a condition's imposed
flux reads the same face states.

**The step.** The central difference's symbol is
``i \sum_l 2a_l \sin(l\theta)/h``, whose largest magnitude is 1, 1.3722, 1.5860
and 1.7306 at orders 2, 4, 6 and 8. A Runge-Kutta scheme's stability on the
imaginary axis bounds ``\Delta t`` times that, so the space shortens the two-point
step by its inverse and a CFL number means the same at every order.

## The transport terms

A conservative difference of order ``2L`` must hold the flux function, the face
sum of the cell values the central difference prescribes, not the flux at the
face. With a coefficient that varies with the state, a Sutherland viscosity,
the stress's work, the density in Fick's law, the general way to it is to form
each cell's transport flux along each axis from its own state and its gradients
of the order, `CentralDifference` to order 8, and sum them as the split form's
two-point fluxes are summed.

That form takes each second derivative as a first derivative of a first
derivative, and is blind to a mode alternating cell by cell, whose cell
gradients are zero. So each face also carries the flux of the narrow less the
wide normal derivative of each gradient column, at the two cells' mean state:
for a smooth field the two agree to the order, and the correction is of the
truncation error's size; for the alternating mode it is the narrow derivative
itself, which then decays at the narrow second difference's rate. With a
constant coefficient the narrow symbol is at least the wide one at every
wavenumber, so the correction only adds dissipation. At order 2 the terms are the
finite volumes' own, and a face beside a condition takes them at every order.
The halo is the order, since a face reads cells ``L`` along its line and each
of their gradients ``L`` further, and gradients are not exchanged.

## Shock capturing

The route is Chen, Tóth and Gombosi's [ChenTothGombosi2016](@cite), which reuses
what the box has: the WENO weightings and the characteristic projection, the
Riemann fluxes and the hybrid's sensors. A finite-difference face holds the flux
function,

```math
\hat F = f - \frac{h^2}{24} f'' + \frac{7 h^4}{5760} f'''' \quad\text{at the face},
```

so at a face the sensors fail the scheme interpolates the point values to the
face, takes a Riemann flux between the two states, and adds the two derivative
terms from the cells' own fluxes along the line, at sixth order from the three
pairs of cells about the face, weights ``59/1920``, ``-137/3840`` and
``19/3840``. They sum to zero, so the correction, written about the left cell's
flux, is exactly zero for a uniform state.

The interpolation's candidates are quadratics through point values evaluated at
the face, ``(3, -10, 15)/8``, ``(-1, 6, 3)/8`` and ``(3, 6, -1)/8``, with linear
weights ``1/16``, ``10/16`` and ``5/16``; the smoothness indicators and every
weighting are the finite volumes'. Across a discontinuity the correction would
carry the jump of the cells' fluxes into the face, so it is applied only where
TENO keeps every candidate on both sides, and elsewhere the face takes the
Riemann flux alone.

A face's split flux reads half the order of cells along its line, so Ducros'
sensor must pass at every one of them: read at the face's two cells, the faces
two cells from a standing shock took the central flux across it, and the
oscillations ran upstream into a supersonic stream. Ducros' sensor passes a
contact, which has no dilatation, so Sod's and Lax's contacts ring under it
alone; with TENO's sensor beside it they do not. The positivity limiter acts on
the face fluxes after, its argument holding for any conservative difference.

## Beside a condition

Toward a condition the sum narrows to what the box holds, down to the
two-point split flux at the face between the last two cells and at the
condition's own face. A `NonReflectingOutlet`'s transverse terms
[YooIm2007](@cite), entering at `1 - beta` of their size, are unstable there
under a flux with no dissipation. Measured on a lean hydrogen flame's burnt
gas, 1 m/s and 1425 K on a strip periodic across at 62 um, a pressure pulse
varying across it: a transverse velocity grows at the outlet an e-fold a
microsecond, at orders 2, 4 and 6 and on the finite volumes under KEEP's flux
on cell states alike; every share of the transverse terms grows, more slowly as
`beta` rises, and `beta = 1` holds. HLLC's flux with van Leer's limiter on the
finite volumes holds it. An explicit filter of order 6 to 10 after every step,
as S3D filters its central scheme, delays it by a factor of four and does not
hold it, and one shifted to stay inside the domain beside a condition is
itself unstable. HLLC's flux at the condition's own face fails sooner, and on
the order-4 face alone too; at the face between the last two cells it holds
the pulse to 200 us within 5 Pa, and the flame strip of
'thermodiffusive_2D.jl' at order 6, which failed at 20 us, to 60 us. So
`RiemannClosure(flux)` gives that face, and that face alone, `flux` between its
two cells' states (`closureFluxes!`, after the split form's fluxes); a uniform
state is steady under it, and the default, `SplitClosure()`, is the split form
as it was.

## What was measured

| case | result |
|---|---|
| a steady vortex | the design order at 4, 6 and 8 |
| a uniform state, a pressure equilibrium | exactly kept |
| the kinetic energy at a uniform pressure | moved by round-off |
| a smooth wave, every face shock captured | fifth order |
| Sod's and Lax's tubes | against the exact solution |
| the Taylor-Green vortex at Re 1600, 32³ | the dissipation rate's peak 0.01093 at ``t = 9.1`` against the spectral DNS's 0.0127 near 9, each order from 2 to 8 nearer |
| the Taylor-Green vortex, 64³, order 6 | 0.01296 at ``t = 8.8`` |
| a laminar one-step flame | its speed converges at the space's order: order 4 at 3.5 to 4.3 |
